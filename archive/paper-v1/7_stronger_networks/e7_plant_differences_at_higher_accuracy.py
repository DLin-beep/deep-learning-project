"""Do the differences between plant models hold on the most accurate network (PanDerm), and do they survive
fine-tuning (PanDerm and DINOv2 ViT-B)?

The tests and decision rules were fixed before any run. Frozen
networks are tested few-shot at 224 px and scored as in e3_label_swaps_dinov2.py. Fine-tuning follows the recipe of
e4_finetune_all.py. The head starts as the frozen logistic regression on the condition's readout chosen on
validation. Then the whole network is trained for 100 SGD steps (batch 32, momentum 0.9, weight decay 1e-4, cosine
schedule, gradient clipping 1) on the k = 20 HAM10000 shots of draws 0-2. Each batch's gradient is summed over
micro-batches, which gives the same update in less memory. The fine-tuned networks are scored on each split's
HAM10000 test lesions and on the ISIC 2018 test set.
Steps (SLURM jobs in longleaf/7_stronger_networks/plant_differences_at_higher_accuracy/):
  check            step 0 of the fine-tuned network reproduces the frozen classifier on ISIC; one timed run (GPU)
  train --task i   PanDerm on PlantVillage, healthy vs diseased or species only, one seed (GPU; i in 0-11)
  features         the new PanDerm networks on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             correctness of every PanDerm network on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  recipe --task i  fine-tuning learning rate on split 0's validation set (GPU; 0 DINOv2 ViT-B, 1 PanDerm)
  run --task i     fine-tuning for one network x split x draw (GPU; i in 0-29: 0-14 DINOv2 ViT-B, 15-29 PanDerm)
  summarize        -> pilot/out_s39/summary.txt (CPU)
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

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e4_pilot_finetune as FT   # noqa: E402
import e4_finetune_all as S2     # noqa: E402
import e7_stronger_networks as S22    # noqa: E402
import e3_label_swaps_dinov2 as S28    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s39"
SEEDS = S22.SEEDS
B = "vitl_panderm"
NEW = ["plant_disease2", "plant_species"]
RUNS = list(itertools.product(NEW, SEEDS))
NETS = {B: ["imagenet", "plant"] + NEW}
NAMES = {(B, "imagenet"): "PanDerm", (B, "plant"): "PanDerm, 38 classes",
         (B, "plant_disease2"): "PanDerm, healthy vs diseased", (B, "plant_species"): "PanDerm, species only"}
COMPS = [((B, "plant"), (B, "plant_species")),             # D1
         ((B, "plant_disease2"), (B, "plant_species")),    # D1
         ((B, "plant"), (B, "imagenet")),
         ((B, "plant_disease2"), (B, "imagenet")),
         ((B, "plant_species"), (B, "imagenet")),
         ((B, "plant_disease2"), (B, "plant"))]

# ---------------------------------------------------------------- fine-tuning
FT_NETS = ["vitb_dinov2", B]
FT_NAMES = {"vitb_dinov2": "DINOv2 ViT-B", B: "PanDerm"}
FAMS = ["imagenet", "plant", "plant_species"]
FAM_NAMES = {"imagenet": "as it comes", "plant": "38 classes", "plant_species": "species only"}
FT_SEEDS = [0, 1, 2]
K = 20
DRAWS = [0, 1, 2]
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
RECIPE_DRAWS = [0, 1]
MICRO = {"vitb_dinov2": 16, B: 8}                  # images per micro-batch, so full fine-tuning fits a 16 GB GPU
TESTS = {"ISIC 2018 test": "isic_pred", "HAM10000": "te_pred"}
FT_COMPS = [(("ft", "imagenet"), ("frozen", "imagenet")),        # D2
            (("ft", "plant"), ("ft", "plant_species")),          # D3 (DINOv2 ViT-B)
            (("ft", "plant"), ("ft", "imagenet")),
            (("ft", "plant_species"), ("ft", "imagenet")),
            (("frozen", "plant"), ("frozen", "plant_species")),
            (("frozen", "plant"), ("frozen", "imagenet")),
            (("ft", "plant"), ("frozen", "plant"))]


def cond(fam, t):
    return "imagenet" if fam == "imagenet" else f"{fam}_s{t}"


def ft_conds(b):
    return [cond(f, t) for f in FAMS for t in ([0] if f == "imagenet" else FT_SEEDS)]


def ft_tasks():
    return list(itertools.product(FT_NETS, S1.SPLITS, DRAWS))


def ft_dir(b):
    return OUT / "ft" / b


def setup():
    """HAM10000 with the frozen analysis's splits and shots (S1.KS unchanged), its 256 px training cache, and ISIC."""
    return S2.setup("ham"), S4.load_isic("isic_test")[1]


def finetune(net, imgs, ys, lr, seed, dev, micro):
    """FT.finetune with each batch's gradient summed over micro-batches (ViTs have no BatchNorm). The augmentations and
    the update are the same as for one batch of 32."""
    params = list(net.parameters())
    opt = torch.optim.SGD(params, lr=lr, momentum=FT.MOMENTUM, weight_decay=FT.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FT.STEPS)
    lossf = nn.CrossEntropyLoss()
    torch.manual_seed(seed)                       # after model construction, which consumes the RNG
    g = torch.Generator().manual_seed(seed)
    ys = torch.as_tensor(ys, dtype=torch.long)
    log, tot, correct, n, gsum = [], 0.0, 0, 0, 0.0
    for step in range(FT.STEPS):
        net.train()
        bi = torch.randint(0, len(imgs), (FT.BATCH,), generator=g)
        x, yb = FT.augment(imgs, bi, dev), ys[bi].to(dev)
        opt.zero_grad()
        parts, loss = [], 0.0
        for xs, ysb in zip(x.split(micro), yb.split(micro)):
            out = net(xs)
            part = lossf(out, ysb) * len(ysb) / len(yb)
            if not torch.isfinite(part):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")
            part.backward()
            parts.append(out.detach()); loss += part.item()
        logits = torch.cat(parts)
        gsum += float(torch.nn.utils.clip_grad_norm_(params, FT.CLIP))
        opt.step(); sched.step()
        tot += loss * FT.BATCH; correct += (logits.argmax(1) == yb).sum().item(); n += FT.BATCH
        if (step + 1) % 10 == 0:
            log.append(dict(step=step + 1, loss=tot / n, train_acc=correct / n, grad_norm=gsum / 10))
            tot, correct, n, gsum = 0.0, 0, 0, 0.0
    return log


def start_net(b, c, sp, d, data, dev):
    """Backbone and step-0 head, the frozen logistic regression on the condition's validation-chosen readout."""
    y, splits = data[1], data[3]
    r = S2.chosen_readout(S2.frozen_preds(b, "ham", c), b, sp, K)
    idx = splits[sp]["shots"][K][d]
    return S2.make_net(b, "ham", c, r, y, idx, dev), r, idx


def one_run(b, c, sp, d, lr, data, evals, dev):
    """Fine-tune one condition on one draw's shots; predict every (images, indices) pair in evals."""
    net, r, idx = start_net(b, c, sp, d, data, dev)
    imgs = S2.shot_images(data[5], idx, dev)
    log = finetune(net, imgs, data[1][idx], lr, FT.run_seed(sp, K, d), dev, MICRO[b])
    preds = {name: FT.predict(net, images, ix, dev) for name, (images, ix) in evals.items()}
    del net, imgs
    FT.free_memory(dev)
    return preds, r, log


def check():
    """Step 0 must give the frozen classifier's ISIC predictions on at least 99% of the images (features are stored
    in float16), for both networks as they come (split 0, k = 20, draw 0). Then one run is timed, with peak memory."""
    dev = FT.gpu_setup()
    data, isic = setup()
    every = (isic, np.arange(len(isic)))
    for b in FT_NETS:
        net, r, _ = start_net(b, "imagenet", 0, 0, data, dev)
        p = FT.predict(net, *every, dev)
        ref = np.load(S4.OUT / b / "isic_test" / "ext_imagenet.npz")[f"best|0|{K}"][0]
        agree = float((p == ref).mean())
        print(f"{b}: step 0 gives the frozen classifier's ISIC predictions on {100 * agree:.2f}% of images "
              f"(readout {r})", flush=True)
        assert agree >= 0.99, "the fine-tuning network does not start from the frozen classifier"
        del net
        FT.free_memory(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        _, _, log = one_run(b, "imagenet", 0, 0, 1e-3, data, {"isic": every}, dev)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else float("nan")
        print(f"{b}: one run in {time.time() - t0:.0f}s on {FT.gpu_name(dev)}, peak memory {peak:.1f} GB; "
              f"last training loss {log[-1]['loss']:.3f}, accuracy {log[-1]['train_acc']:.2f}", flush=True)


def recipe(b):
    dev = FT.gpu_setup()
    path = ft_dir(b) / "recipe.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.load(open(path))["rows"] if path.exists() else []
    done = {(row["lr"], row["cond"], row["draw"]) for row in rows}
    data, _ = setup()
    y, nc, val = data[1], data[2], data[3][0]["val"]
    for d in RECIPE_DRAWS:
        for lr in LRS:
            for c in ["imagenet", "plant_s0", "plant_species_s0"]:
                if (lr, c, d) in done:
                    continue
                t0 = time.time()
                try:
                    p, r, log = one_run(b, c, 0, d, lr, data, {"val": (data[4], val)}, dev)
                    vba = 100 * S1.Q.balanced_acc(p["val"], y[val], nc)
                except FloatingPointError as e:
                    print(f"DIVERGED {b} d{d} lr{lr} {c}: {e}", flush=True)
                    nan = float("nan")
                    log, vba, r = [dict(loss=nan, train_acc=nan, grad_norm=nan)], 100 / nc, "diverged"
                    FT.free_memory(dev)
                rows.append(dict(draw=d, lr=lr, cond=c, readout=r, val_ba=vba, final_loss=log[-1]["loss"],
                                 final_train_acc=log[-1]["train_acc"], first_grad_norm=log[0]["grad_norm"],
                                 sec=round(time.time() - t0)))
                done.add((lr, c, d))
                print(rows[-1], flush=True)
                json.dump(dict(rows=rows), open(path, "w"), indent=1)
    mean = pd.DataFrame(rows).groupby("lr").val_ba.mean()
    chosen = float(mean.idxmax())
    json.dump(dict(rows=rows, chosen=chosen), open(path, "w"), indent=1)
    print(mean.round(2).to_string()); print(f"{b}: chosen learning rate {chosen:g}")
    if chosen in (min(LRS), max(LRS)):
        print(f"WARNING: {b}: the best learning rate is at the edge of the grid ({chosen:g})")


def run(b, sp, d):
    dev = FT.gpu_setup()
    lr = json.load(open(ft_dir(b) / "recipe.json"))["chosen"]
    runs = ft_dir(b) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    data, isic = setup()
    y, nc, te = data[1], data[2], data[3][sp]["te"]
    evals = {"te_pred": (data[4], te), "isic_pred": (isic, np.arange(len(isic)))}
    todo = [c for c in ft_conds(b) if not (runs / S2.run_name(c, sp, K, d)).exists()
            and not (runs / ("diverged_" + S2.run_name(c, sp, K, d))).exists()]
    print(f"{b} split {sp} draw {d} on {FT.gpu_name(dev)}: {len(todo)} runs to do; lr {lr:g}", flush=True)
    for c in todo:
        t0 = time.time()
        name = S2.run_name(c, sp, K, d)
        try:
            p, r, log = one_run(b, c, sp, d, lr, data, evals, dev)
        except FloatingPointError as e:
            (runs / ("diverged_" + name)).write_text(str(e))
            print(f"DIVERGED {c} sp{sp} d{d}: {e}", flush=True)
            FT.free_memory(dev)
            continue
        tmp = runs / ("tmp_" + name)
        np.savez(tmp, **p, readout=r, lr=lr, log=json.dumps(log), sec=time.time() - t0, device=FT.gpu_name(dev))
        os.replace(tmp, runs / name)
        print(f"{c} ({r}): HAM10000 test BA {100 * S1.Q.balanced_acc(p['te_pred'], y[te], nc):.1f}, "
              f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- summary
def ft_correct(b, yte, ye):
    """Correctness (draws x test images) at k = 20, frozen and fine-tuned, keyed (test, mode, condition) -> split."""
    runs = ft_dir(b) / "runs"
    missing = [S2.run_name(c, sp, K, d) for c in ft_conds(b) for sp in S1.SPLITS for d in DRAWS
               if not (runs / S2.run_name(c, sp, K, d)).exists()]
    assert not missing, f"{b}: {len(missing)} fine-tuning runs missing or diverged, e.g. {missing[:3]}"
    C = {}
    for c in ft_conds(b):
        S = S2.frozen_preds(b, "ham", c)
        E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
        for sp in S1.SPLITS:
            r = S2.chosen_readout(S, b, sp, K)
            zs = [np.load(runs / S2.run_name(c, sp, K, d)) for d in DRAWS]
            assert all(str(z["readout"]) == r for z in zs)
            frozen = {"HAM10000": S[f"{r}|{sp}|{K}|test_pred"][DRAWS], "ISIC 2018 test": E[f"best|{sp}|{K}"][DRAWS]}
            truth = {"HAM10000": yte[sp], "ISIC 2018 test": ye}
            for test, key in TESTS.items():
                C.setdefault((test, "frozen", c), {})[sp] = frozen[test] == truth[test][None]
                C.setdefault((test, "ft", c), {})[sp] = np.stack([z[key] for z in zs]) == truth[test][None]
    return C


def ft_scores():
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    boot = {"ISIC 2018 test": (S4._boot_ext(len(ye), ye, FT_SEEDS), {sp: ye for sp in S1.SPLITS}),
            "HAM10000": (S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7, FT_SEEDS),
                         yte)}
    levels, gains = [], []
    for b in FT_NETS:
        C = ft_correct(b, yte, ye)
        get = lambda test, x, t, sp: C[test, x[0], cond(x[1], t)][sp].mean(0)
        for test, (Bx, yt) in boot.items():
            for m, f in itertools.product(["frozen", "ft"], FAMS):
                seeds = [0] if f == "imagenet" else FT_SEEDS
                ba = np.mean([np.mean([C[test, m, cond(f, t)][sp][:, yt[sp] == c].mean() for c in range(7)])
                              for t in seeds for sp in S1.SPLITS])
                levels.append(dict(network=FT_NAMES[b], labels=FAM_NAMES[f], mode=m, test=test, ba=100 * ba))
            for a, c0 in FT_COMPS:
                gg, lo, hi, cells = Bx.gain(lambda t, sp: get(test, a, t, sp) - get(test, c0, t, sp))
                gains.append(dict(network=FT_NAMES[b], comparison=f"{FAM_NAMES[a[1]]} {a[0]} - "
                                  f"{FAM_NAMES[c0[1]]} {c0[0]}", test=test, gain=100 * gg, lo=100 * lo, hi=100 * hi,
                                  cells=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    return pd.DataFrame(levels), pd.DataFrame(gains)


def summarize():
    order, levels, gains, get = S28.score(NETS, NAMES, COMPS, OUT)
    ft_levels, ft_gains = ft_scores()
    fget = lambda net, comp: ft_gains[(ft_gains.network == net) & (ft_gains.comparison == comp)
                                      & (ft_gains.test == "ISIC 2018 test")].iloc[0]
    d1 = all(get(*c).lo > 0 for c in COMPS[:2])
    d2 = all(fget(n, "as it comes ft - as it comes frozen").lo > 0 for n in FT_NAMES.values())
    d3 = bool(fget("DINOv2 ViT-B", "38 classes ft - species only ft").lo > 0)
    rules = pd.DataFrame([dict(rule="D1", test="PanDerm, frozen: the 38 classes and healthy vs diseased each beat "
                               "species only", holds=d1),
                          dict(rule="D2", test="fine-tuning raises both networks as they come", holds=d2),
                          dict(rule="D3", test="DINOv2 ViT-B, fine-tuned: the 38 classes still beat species only",
                               holds=d3)])
    reading = ("The difference between plant models holds at higher accuracy, on both routes to it." if d1 and d3 else
               "Plant labels still matter on the strongest frozen network, but fine-tuning erases the difference."
               if d1 else
               "The difference survives fine-tuning on a general-purpose network, but not on a skin foundation model."
               if d3 else
               "The plant effect belongs to weaker, frozen, general-purpose networks.")
    added = ", ".join(f"{fget(n, 'as it comes ft - as it comes frozen').gain:+.1f} for {n}" for n in FT_NAMES.values())
    reading += f" Fine-tuning at k = {K} changes ISIC balanced accuracy by {added} (points, as they come)."
    lrs = {FT_NAMES[b]: json.load(open(ft_dir(b) / "recipe.json"))["chosen"] for b in FT_NETS}
    learn = S28.learnability(B, RUNS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("ft_levels", ft_levels), ("ft_gains", ft_gains),
                     ("verdict", rules)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    txt = lambda df: [f"{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] {r.cells}" for r in df.itertuples()]
    gains, ft_gains = gains.assign(txt=txt(gains)), ft_gains.assign(txt=txt(ft_gains))
    L = ["Leaves to Lesions -- plant differences at higher accuracy (tests fixed in "
         "pilot/7_stronger_networks/plan_plant_differences_at_higher_accuracy.md before any run).", "",
         "Frozen (224 px): balanced accuracy (%), mean over k (ISIC and HAM10000 k = 5/20/50; PAD-UFES-20 and HIBA "
         "k = 5/20; 6 seeds):\n",
         levels.pivot(index="network", columns="test", values="ba").reindex(list(NAMES.values()))[order].round(1)
         .to_string(), "",
         "PanDerm on PlantVillage, final training accuracy: "
         + "; ".join(f"{s} {', '.join(f'{v:.3f}' for v in grp.train_acc)}" for s, grp in learn.groupby("source")), "",
         "Frozen: paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS])[order].to_string(), "",
         f"Fine-tuned at k = {K} (draws {DRAWS}, plant seeds {FT_SEEDS}, 5 splits; learning rate chosen on split 0's "
         f"validation set: " + ", ".join(f"{n} {v:g}" for n, v in lrs.items()) + "). Balanced accuracy (%):\n",
         ft_levels.pivot_table(index=["network", "labels"], columns=["test", "mode"], values="ba").round(1)
         .to_string(), "",
         "Fine-tuned: paired differences in points (95% CI, seed x split cells positive):\n",
         ft_gains.pivot_table(index=["network", "comparison"], columns="test", values="txt", aggfunc="first")
         .to_string(), "",
         "Pre-registered predictions (ISIC 2018 test):\n", rules.set_index("rule").to_string(), "",
         "Reading: " + reading]
    out = "\n".join(L)
    (OUT / "summary.txt").write_text(out)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "train", "features", "evaluate", "skin", "recipe", "run", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    S22.NETS, S22.OUT = NETS, OUT                  # the comparison's conds() and PAD-UFES-20 / HIBA step, for these nets
    old = {(B, c) for c in ["imagenet"] + [f"plant_s{t}" for t in SEEDS]}
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "features":
        S28.features(NETS, old)
    elif a.step == "evaluate":
        S28.evaluate(NETS, old)
    elif a.step == "recipe":
        recipe(FT_NETS[a.task])
    elif a.step == "run":
        run(*ft_tasks()[a.task])
    else:
        {"check": check, "skin": S22.skin, "summarize": summarize}[a.step]()
