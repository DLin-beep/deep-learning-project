"""Full fine-tuning (stage 2) of every backbone x target cell of the screen, source_screen.py.

For each backbone (4) x target (3), ImageNet and every source run (4 sources x 3 seeds) are fine-tuned on k = 20 and
k = 50 shots per class. This covers 5 grouped splits and the first 3 of the screen's 20 frozen draws, so every
fine-tuned run is paired with a frozen run on the same images.

The recipe is that of the pilot fine-tuning (pilot_finetune.py, ResNet-50 on HAM10000). The head starts as the
frozen logistic regression on the condition's readout chosen on validation, so step 0 is the frozen classifier. Then
the whole network is trained for 100 SGD steps (batch 32, momentum 0.9, weight decay 1e-4, cosine schedule, gradient
clipping 1), with ResNet BatchNorm statistics frozen. The learning rate per backbone x target x k comes from
{1e-3, 3e-3, 1e-2, 3e-2} and is chosen on split 0's validation set (2 draws x ImageNet / plant_s0 / food_s0). Where
the best value is the largest of the grid, the grid is extended by {1e-1, 3e-1} for that cell (recipe --extend), by
the same rule as in the pilot. Test images are never used for that choice.

Training crops come from a 256x256 uint8 cache per target (shorter side resized to 256, centre crop), so large
originals (DDR fundus photographs are up to 2,700 px) are not decoded in every run.

Steps:
  cache256 --target X   training-resolution cache (CPU)
  recipe --task i       learning-rate search for one backbone x target (GPU; i in 0-11)
  run --task i          fine-tuning for one backbone x target x draw (GPU; i in 0-35)
  run_extra --task d    DINO ViT-S / HAM10000 only: source seeds 3-5 from credibility_checks.py (GPU; d in 0-2)
  summarize_extra       6-seed table for that cell -> outputs/finetune_all/extra_seeds.txt (CPU)
  summarize             tables and paired gains -> outputs/finetune_all/summary.txt (CPU)
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P        # noqa: E402
import pilot_finetune as FT    # noqa: E402  (Head, fit_head, augment, finetune, predict, gpu_setup, ...)
import source_screen as S1      # noqa: E402
from common.data import cache_images as _cache_images  # noqa: E402

OUT = P.ROOT / "outputs" / "finetune_all"
KS = [20, 50]
DRAWS = [0, 1, 2]
LRS = [1e-3, 3e-3, 1e-2, 3e-2]
LRS_EXT = [1e-1, 3e-1]          # added for the cells whose best value on LRS was its largest
RECIPE_DRAWS = [0, 1]
RECIPE_CONDS = ["imagenet", "plant_s0", "food_s0"]
TRAIN_RES = 256


def ft_conditions():
    return ["imagenet"] + [f"{s}_s{t}" for s in getattr(S1, "MAIN_SOURCES", S1.SOURCES) for t in S1.SEEDS]


EXTRA_CELL = ("vits_dino", "ham")                     # the one cell with a frozen gain gets credibility_checks.py's 6 seeds
EXTRA_SEEDS = [3, 4, 5]
EXTRA_CONDS = [f"{s}_s{t}" for s in ["plant", "food"] for t in EXTRA_SEEDS]


def bn_mode(b):
    return "train" if S1.is_vit(b) else "frozen"      # ViTs have no BatchNorm; ResNets keep their own statistics


def cells():
    return list(itertools.product(S1.BACKBONES, S1.TARGETS))


# ---------------------------------------------------------------- data
def setup(t):
    tab, eval_images = S1.load_target(t)
    y, g, nc = tab["y"].values, tab["group"].values, S1.n_classes(t)
    splits = S1.make_splits(y, g, nc)
    train_images = np.load(S1.OUT / "cache" / f"{t}_u8_{TRAIN_RES}.npy", mmap_mode="r")
    return tab, y, nc, splits, eval_images, train_images


def frozen_preds(b, t, cond):
    return np.load(S1.OUT / b / t / f"preds_{cond}.npz")


def chosen_readout(S, b, sp, k):
    return max(S1.readouts(b), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, b, backbone, keys, head):
        super().__init__()
        self.b, self.backbone, self.keys, self.head = b, backbone, keys, head

    def forward(self, x):
        f = S1.stage_features(self.b, self.backbone, x)
        return self.head(torch.cat([f[k] for k in self.keys], 1))


_FEATS = {}


def make_net(b, t, cond, r, y, idx, dev):
    if (b, t, cond) not in _FEATS:                  # each job fine-tunes ~13 conditions hundreds of times
        _FEATS[b, t, cond] = dict(np.load(S1.OUT / b / t / f"feats_{cond}.npz"))
    F = _FEATS[b, t, cond]
    X, dims = S1.readout(F, r, b)
    keys = S1.stages(b) if r == "cat" else [r]
    return Net(b, S1.build(b, cond), keys, FT.fit_head(X, y, idx, dims)).to(dev)


def shot_images(train_images, idx, dev):
    return [torch.from_numpy(np.array(train_images[i])).to(dev) for i in idx]


def one_run(b, t, cond, sp, k, d, lr, data, eval_idx, dev):
    tab, y, nc, splits, eval_images, train_images = data
    S = frozen_preds(b, t, cond)
    r = chosen_readout(S, b, sp, k)
    idx = splits[sp]["shots"][k][d]
    net = make_net(b, t, cond, r, y, idx, dev)
    imgs = shot_images(train_images, idx, dev)
    log = FT.finetune(net, imgs, y[idx], lr, bn_mode(b), FT.run_seed(sp, k, d), dev)
    pred = FT.predict(net, eval_images, eval_idx, dev)
    del net, imgs
    FT.free_memory(dev)
    return pred, r, log


# ---------------------------------------------------------------- recipe and runs
def recipe(b, t, lrs=LRS):
    dev = FT.gpu_setup()
    path = OUT / b / t / "recipe.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.load(open(path))["rows"] if path.exists() else []
    done = {(row["k"], row["lr"], row["cond"], row["draw"]) for row in rows}
    data = setup(t)
    y, nc, val = data[1], data[2], data[3][0]["val"]
    for k in KS:
        for d in RECIPE_DRAWS:
            for lr in lrs:
                for c in RECIPE_CONDS:
                    if (k, lr, c, d) in done:
                        continue
                    t0 = time.time()
                    try:
                        pv, r, log = one_run(b, t, c, 0, k, d, lr, data, val, dev)
                        vba = 100 * S1.Q.balanced_acc(pv, y[val], nc)
                    except FloatingPointError as e:
                        print(f"DIVERGED {b} {t} k{k} d{d} lr{lr} {c}: {e}", flush=True)
                        nan = float("nan")
                        log, vba, r = [dict(loss=nan, train_acc=nan, grad_norm=nan)], 100 / nc, "diverged"
                    S = frozen_preds(b, t, c)
                    rows.append(dict(k=k, draw=d, lr=lr, cond=c, readout=r, val_ba=vba,
                                     frozen_val_ba=100 * S[f"{chosen_readout(S, b, 0, k)}|0|{k}|val_ba"][d],
                                     final_loss=log[-1]["loss"], final_train_acc=log[-1]["train_acc"],
                                     first_grad_norm=log[0]["grad_norm"], sec=round(time.time() - t0)))
                    done.add((k, lr, c, d))
                    print(rows[-1], flush=True)
                    json.dump(dict(rows=rows), open(path, "w"), indent=1)
    tdf = pd.DataFrame(rows)
    mean = tdf.groupby(["k", "lr"]).val_ba.mean()
    chosen = {str(k): float(mean.loc[k].idxmax()) for k in KS}
    json.dump(dict(rows=rows, chosen=chosen), open(path, "w"), indent=1)
    print(mean.round(2).to_string()); print("chosen:", chosen)
    for k, lr in chosen.items():
        if lr == max(lrs):
            print(f"WARNING: {b} {t} k={k}: best learning rate is the largest in the grid ({lr:g})")


def run_name(cond, sp, k, d):
    return f"{cond}__sp{sp}__k{k}__d{d}.npz"


def run(b, t, draws, conds=None):
    dev = FT.gpu_setup()
    chosen = json.load(open(OUT / b / t / "recipe.json"))["chosen"]
    runs = OUT / b / t / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    data = setup(t)
    y, nc, splits = data[1], data[2], data[3]
    todo = [(c, sp, k, d) for d in draws for sp in S1.SPLITS for k in KS for c in (conds or ft_conditions())
            if not (runs / run_name(c, sp, k, d)).exists() and not (runs / ("diverged_" + run_name(c, sp, k, d))).exists()]
    print(f"{b} {t} draws {draws} on {FT.gpu_name(dev)}: {len(todo)} runs to do; lr {chosen}", flush=True)
    t_start = time.time()
    for n, (c, sp, k, d) in enumerate(todo, 1):
        t0 = time.time()
        te = splits[sp]["te"]
        try:
            pred, r, log = one_run(b, t, c, sp, k, d, chosen[str(k)], data, te, dev)
        except FloatingPointError as e:
            (runs / ("diverged_" + run_name(c, sp, k, d))).write_text(str(e))
            print(f"DIVERGED {c} sp{sp} k{k} d{d}: {e}", flush=True)
            FT.free_memory(dev)
            continue
        tmp = runs / ("tmp_" + run_name(c, sp, k, d))
        np.savez(tmp, pred=pred, readout=r, lr=chosen[str(k)], log=json.dumps(log), sec=time.time() - t0,
                 device=FT.gpu_name(dev))
        os.replace(tmp, runs / run_name(c, sp, k, d))
        eta = (time.time() - t_start) / n * (len(todo) - n) / 3600
        print(f"[{n}/{len(todo)}] {c} sp{sp} k{k} d{d} ({r}): test BA {100 * S1.Q.balanced_acc(pred, y[te], nc):.1f} "
              f"{time.time() - t0:.0f}s ETA {eta:.1f}h", flush=True)


# ---------------------------------------------------------------- summary
def analyze(b, t):
    tab, _ = S1.load_target(t)
    y, g, nc = tab["y"].values, tab["group"].values, S1.n_classes(t)
    runs = OUT / b / t / "runs"
    conds = ft_conditions()
    S = {c: frozen_preds(b, t, c) for c in conds}
    te = {sp: S["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
    yte = {sp: y[te[sp]] for sp in S1.SPLITS}
    gidx = {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}
    B = S1.Boot(yte, gidx, nc)
    have = lambda c, sp, k, d: (runs / run_name(c, sp, k, d)).exists()
    draws = {k: [d for d in DRAWS if all(have(c, sp, k, d) for c in conds for sp in S1.SPLITS)] for k in KS}
    ks = [k for k in KS if draws[k]]
    if not ks:                                       # no draw has every run yet
        return [], [], draws, pd.DataFrame(), 0
    fams = ["imagenet"] + getattr(S1, "MAIN_SOURCES", S1.SOURCES)
    cond_for = lambda fam, t_: "imagenet" if fam == "imagenet" else f"{fam}_s{t_}"
    CB, logs = {}, []
    for fam in fams:
        for t_ in S1.SEEDS:
            c = cond_for(fam, t_)
            for sp in S1.SPLITS:
                for k in ks:
                    r = chosen_readout(S[c], b, sp, k)
                    fz = S[c][f"{r}|{sp}|{k}|test_pred"][draws[k]]
                    zs = [np.load(runs / run_name(c, sp, k, d)) for d in draws[k]]
                    assert all(str(z["readout"]) == r for z in zs)
                    CB[fam, t_, sp, k, "frozen"] = (fz == yte[sp][None]).mean(0)
                    CB[fam, t_, sp, k, "ft"] = (np.stack([z["pred"] for z in zs]) == yte[sp][None]).mean(0)
                    if fam != "imagenet" or t_ == S1.SEEDS[0]:
                        logs += [dict(fam=fam, k=k, **json.loads(str(z["log"]))[-1]) for z in zs]
    acc, gains = [], []
    for fam in fams:
        for k in ks:
            for m in ["frozen", "ft"]:
                acc.append(dict(backbone=b, target=t, family=fam, k=k, mode=m,
                                ba=100 * np.mean([B.ba(CB[fam, t_, sp, k, m], sp) for t_ in S1.SEEDS for sp in S1.SPLITS])))
    comps = ([(s, "ft", "imagenet", "ft") for s in getattr(S1, "MAIN_SOURCES", S1.SOURCES)] + [(f, "ft", f, "frozen") for f in fams]
             + [(s, "ft", "food", "ft") for s in getattr(S1, "MAIN_SOURCES", S1.SOURCES) if s != "food"])
    for a, ma, c, mc in comps:
        for k in ks + ["mean"]:
            kk = ks if k == "mean" else [k]
            gg, lo, hi, cl = B.gain(lambda t_, sp: np.mean([CB[a, t_, sp, x, ma] - CB[c, t_, sp, x, mc] for x in kk], 0))
            gains.append(dict(backbone=b, target=t, a=f"{a} {ma}", b=f"{c} {mc}", k=k, gain=100 * gg, lo=100 * lo,
                              hi=100 * hi, cells_pos=int(sum(x > 0 for x in cl)), cells=len(cl)))
    n_div = len(list(runs.glob("diverged_*")))
    return acc, gains, draws, pd.DataFrame(logs), n_div


def summarize():
    acc, gains, notes, logs = [], [], [], []
    for b, t in cells():
        runs = OUT / b / t / "runs"
        if not runs.exists() or not any(runs.glob("*.npz")):
            continue
        a, g, draws, lg, n_div = analyze(b, t)
        if not g:
            continue
        acc += a; gains += g
        rec = json.load(open(OUT / b / t / "recipe.json"))["chosen"]
        notes.append(f"{b}/{t}: draws used {draws}; lr {rec}" + (f"; {n_div} diverged runs dropped" if n_div else ""))
        logs.append(lg.assign(backbone=b, target=t))
        print("analyzed", b, t, flush=True)
    acc, gains = pd.DataFrame(acc), pd.DataFrame(gains)
    OUT.mkdir(parents=True, exist_ok=True)
    acc.to_csv(OUT / "accuracy.csv", index=False); gains.to_csv(OUT / "gains.csv", index=False)
    L = ["Leaves to Lesions -- stage 2: full fine-tuning (whole network) for every backbone x target.",
         f"k = {KS}; {len(DRAWS)} draws per split (the first {len(DRAWS)} of stage 1's 20, so frozen and fine-tuned are "
         "paired on the same shots); 3 seeds; "
         "5 grouped splits; 100 SGD steps, batch 32, gradient clip 1; ResNet BatchNorm statistics frozen; learning "
         "rate per backbone x target x k chosen on split 0's validation set. Balanced accuracy (%); CIs: 95% "
         "hierarchical bootstrap (approximate with 3 seeds).", "", "Cells:"] + notes + [""]
    if not gains.empty:
        def table(sel, title):
            g = gains[sel & (gains.k == "mean")]
            g = g.assign(txt=[f"{r.gain:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] {r.cells_pos}/{r.cells}" for r in g.itertuples()])
            L.append(title)
            L.append(g.pivot_table(index=["backbone", "target"], columns="a", values="txt", aggfunc="first").to_string())
            L.append("")
        table(gains.b == "imagenet ft", "Fine-tuned source minus fine-tuned ImageNet, mean over k (points, 95% CI, cells positive):\n")
        table(gains.a.str.endswith(" ft") & gains.b.str.endswith(" frozen"), "Fine-tuned minus frozen, same model and shots:\n")
        table(gains.b == "food ft", "Fine-tuned source minus fine-tuned Food-101:\n")
        L.append("Mean balanced accuracy (%):\n")
        L.append(acc.pivot_table(index=["backbone", "target", "k"], columns=["mode", "family"], values="ba").round(1).to_string())
    if logs:
        lg = pd.concat(logs)
        L.append("\nTraining diagnostics (last 10 steps): mean loss / accuracy / pre-clip gradient norm:\n")
        L.append(lg.groupby(["backbone", "target", "k"])[["loss", "train_acc", "grad_norm"]].mean().round(3).to_string())
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


def summarize_extra():
    """DINO ViT-S / HAM10000 with source seeds 0-5: fine-tuned and frozen, paired on the same shots."""
    import credibility_checks as S4
    b, t = EXTRA_CELL
    tab, _ = S1.load_target(t)
    y, g = tab["y"].values, tab["group"].values
    runs = OUT / b / t / "runs"
    seeds = S1.SEEDS + EXTRA_SEEDS
    conds = ["imagenet"] + [f"{s}_s{t_}" for s in ["plant", "food"] for t_ in seeds]
    S = {c: frozen_preds(b, t, c) for c in conds}
    te = {sp: S["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
    yte = {sp: y[te[sp]] for sp in S1.SPLITS}
    B = S4.BootS(yte, {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}, 7, seeds)
    assert all((runs / run_name(c, sp, k, d)).exists() for c in conds for sp in S1.SPLITS for k in KS for d in DRAWS)
    CB = {}
    for c in conds:
        for sp in S1.SPLITS:
            for k in KS:
                r = chosen_readout(S[c], b, sp, k)
                CB[c, sp, k, "frozen"] = (S[c][f"{r}|{sp}|{k}|test_pred"][DRAWS] == yte[sp][None]).mean(0)
                CB[c, sp, k, "ft"] = (np.stack([np.load(runs / run_name(c, sp, k, d))["pred"] for d in DRAWS])
                                      == yte[sp][None]).mean(0)
    cond_for = lambda fam, t_: "imagenet" if fam == "imagenet" else f"{fam}_s{t_}"
    rows = []
    for a, ma, c0, m0 in [("plant", "ft", "imagenet", "ft"), ("food", "ft", "imagenet", "ft"), ("plant", "ft", "food", "ft"),
                          ("plant", "frozen", "imagenet", "frozen"), ("plant", "frozen", "food", "frozen"),
                          ("imagenet", "ft", "imagenet", "frozen"), ("plant", "ft", "plant", "frozen"),
                          ("food", "ft", "food", "frozen")]:
        for k in KS + ["mean"]:
            kk = KS if k == "mean" else [k]
            gg, lo, hi, cl = B.gain(lambda t_, sp: np.mean([CB[cond_for(a, t_), sp, x, ma] - CB[cond_for(c0, t_), sp, x, m0]
                                                            for x in kk], 0))
            rows.append(dict(comparison=f"{a} {ma} - {c0} {m0}", k=k, gain=100 * gg, lo=100 * lo, hi=100 * hi,
                             cells_pos=f"{sum(x > 0 for x in cl)}/{len(cl)}"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "extra_seeds.csv", index=False)
    txt = (f"DINO ViT-S / HAM10000, fine-tuned and frozen, source seeds {seeds} ({len(DRAWS)} draws x {len(S1.SPLITS)} "
           f"splits; k = {KS}; same recipe as stage 2):\n\n" + df.round(2).to_string(index=False))
    (OUT / "extra_seeds.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# The settings are read at call time, since other scripts reassign some of them.
def cache256(t):
    d = S1.OUT / "cache"
    tab = pd.read_csv(d / f"{t}_index.csv")
    dst = d / f"{t}_u8_{TRAIN_RES}.npy"
    if dst.exists():
        print("exists", dst); return
    i = _cache_images(list(zip(tab["path"], tab["y"])), dst, 256, TRAIN_RES)
    print(f"{t}: cached {i} images at {TRAIN_RES}px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cache256", "recipe", "run", "run_extra", "summarize", "summarize_extra"])
    ap.add_argument("--target", choices=S1.TARGETS)
    ap.add_argument("--task", type=int)
    ap.add_argument("--extend", action="store_true", help="recipe: also try LRS_EXT")
    a = ap.parse_args()
    if a.step == "cache256":
        cache256(a.target if a.task is None else S1.TARGETS[a.task])
    elif a.step == "recipe":
        recipe(*cells()[a.task], lrs=LRS + LRS_EXT if a.extend else LRS)
    elif a.step == "run":
        (b, t), d = cells()[a.task // len(DRAWS)], DRAWS[a.task % len(DRAWS)]
        run(b, t, [d])
    elif a.step == "run_extra":
        run(*EXTRA_CELL, [DRAWS[a.task]], conds=EXTRA_CONDS)
    elif a.step == "summarize_extra":
        summarize_extra()
    else:
        summarize()
