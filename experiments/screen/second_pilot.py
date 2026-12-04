"""Corrected version of the first pilot (first_pilot.py).

Changes from first_pilot.py:
  * 3 training seeds per source (the seed sets the source subset, head init, data order and augmentation).
  * 5 lesion-grouped outer splits. Shots are drawn from an inner train set, and a lesion-grouped validation set is
    used only to pick each condition's best readout (s2 / s3 / s4 / s2+s3+s4).
  * Conditions are compared at their best readouts, so ImageNet is compared at its best layer, not at s4.
  * BatchNorm-only controls: ImageNet weights with the source run's layer3/layer4 BN running statistics.
  * CIs come from a hierarchical bootstrap over training seeds, splits and test lesions.

PILOT_ARCH=deit_s runs the same design on a supervised ImageNet-1k ViT-S/16 (DeiT-S). The last 6 of its 12 blocks are
trained, and the readouts are mean-pooled patch tokens after blocks 6, 9 and 12. ViTs have no BatchNorm, so the
normalisation-only control swaps in the run's LayerNorm parameters of blocks 7-12.

Usage (from the project root):
  ResNet-50: train seeds with first_pilot.train(..., out_dir=OUT2), then
  python experiments/screen/second_pilot.py extract | evaluate [--smoke] | summarize
  ViT:       PILOT_ARCH=deit_s python experiments/screen/second_pilot.py train --source plant --seed 0   (etc.)
             PILOT_ARCH=deit_s python experiments/screen/second_pilot.py extract | evaluate | summarize
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P  # noqa: E402
from common import backbones as _B, heads as _H, splits as _SP  # noqa: E402
from common.backbones import VIT_TRAINED, is_bn_stat, is_ln_param  # noqa: E402
from common.bootstrap import N_BOOT  # noqa: E402
from common.heads import balanced_acc, fit_predict  # noqa: E402

ARCH = os.environ.get("PILOT_ARCH", "resnet50")
assert ARCH in ("resnet50", "deit_s"), ARCH
OUT2 = P.ROOT / "outputs" / ("second_pilot" if ARCH == "resnet50" else "second_pilot_vit")
STAGES = ["s2", "s3", "s4"] if ARCH == "resnet50" else ["b6", "b9", "b12"]
LAST = STAGES[-1]
CTRL = "bn" if ARCH == "resnet50" else "ln"     # normalisation-only control prefix
SEEDS = [0, 1, 2]
SOURCES = ["plant", "food"]
SPLITS = [0, 1, 2, 3, 4]
KS = [5, 20, 50]
REPEATS = 20
EXTRA = [] if ARCH == "resnet50" else ["cls"]      # ViT: CLS token after the final norm (what the head reads)
READOUTS = STAGES + ["cat"] + EXTRA
C = P.C_L2
FAMILIES = ["imagenet"] + SOURCES + [CTRL + s for s in SOURCES]


def conditions():
    return ["imagenet"] + [f"{p}{s}_s{t}" for p in ["", CTRL] for s in SOURCES for t in SEEDS]


def family(cond):
    return cond.split("_s")[0]


def seed_of(cond):
    return None if cond == "imagenet" else int(cond.split("_s")[1])


def is_ctrl_param(k):
    return is_bn_stat(k) if ARCH == "resnet50" else is_ln_param(k)


# ---------------------------------------------------------------- models
def deit_imagenet():
    import timm
    return timm.create_model("deit_small_patch16_224", pretrained=True)


def imagenet_model():
    return P.resnet50_imagenet() if ARCH == "resnet50" else deit_imagenet()


def train_vit(source, seed):
    """Same source subsets and schedule as the ResNet runs. Optimiser follows the ViT fine-tuning recipe
    (Dosovitskiy et al.): SGD with momentum, no weight decay, gradient clipping at norm 1."""
    import torch.nn as nn
    P.seed_all(seed)
    rng = random.Random(seed)
    items, classes = P.plant_items(rng) if source == "plant" else P.food_items(rng)
    print(f"{source} seed {seed}: {len(items)} images, {len(classes)} classes", flush=True)
    dl = torch.utils.data.DataLoader(P.ImageList(items, P.TRAIN_TF), batch_size=P.BATCH, shuffle=True,
                                     num_workers=6, drop_last=True, persistent_workers=True)
    dev = P.device()
    m = deit_imagenet()
    m.reset_classifier(len(classes))
    trainable = tuple(f"blocks.{i}." for i in VIT_TRAINED) + ("norm.", "head.")
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith(trainable)
    m.to(dev)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=P.LR, momentum=0.9, weight_decay=0.0)
    steps = P.EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    lossf = nn.CrossEntropyLoss()
    log = []
    for ep in range(P.EPOCHS):
        m.train()
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            logits = m(x)
            loss = lossf(logits, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
        rec = dict(epoch=ep + 1, loss=tot / n, train_acc=correct / n, sec=round(time.time() - t0))
        log.append(rec); print(rec, flush=True)
    OUT2.mkdir(parents=True, exist_ok=True)
    tag = f"{source}_s{seed}"
    torch.save({k: v.cpu() for k, v in m.state_dict().items() if not k.startswith("head.")},
               OUT2 / f"backbone_{tag}.pt")
    json.dump(dict(source=source, seed=seed, steps=steps, log=log), open(OUT2 / f"train_{tag}.json", "w"), indent=1)


# ---------------------------------------------------------------- features
def build(cond):
    m = imagenet_model()
    if cond == "imagenet":
        return m
    ctrl = cond.startswith(CTRL)
    sd = torch.load(OUT2 / f"backbone_{cond[len(CTRL):] if ctrl else cond}.pt")
    if ctrl:
        sd = {k: v for k, v in sd.items() if is_ctrl_param(k)}
        if ARCH == "resnet50":
            n_expected = 2 * sum(1 for n, mod in m.named_modules()
                                 if n.startswith(("layer3", "layer4")) and isinstance(mod, torch.nn.BatchNorm2d))
        else:
            n_expected = 4 * len(VIT_TRAINED)   # norm1/norm2 x weight/bias per trained block
        assert len(sd) == n_expected, (len(sd), n_expected)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    if not ctrl:
        head = {"fc.weight", "fc.bias"} if ARCH == "resnet50" else {"head.weight", "head.bias"}
        assert set(missing) == head, missing
    return m


@torch.no_grad()
def extract():
    if ARCH == "resnet50":
        # The first pilot's features came from the same code path, so they are reused for seed 0.
        for old, new in [("imagenet", "imagenet"), ("plant", "plant_s0"), ("food", "food_s0")]:
            dst = OUT2 / f"feats_{new}.npz"
            if not dst.exists() and (P.OUT / f"feats_{old}.npz").exists():
                dst.write_bytes((P.OUT / f"feats_{old}.npz").read_bytes())
    df = P.ham_table()
    dl = torch.utils.data.DataLoader(P.ImageList(list(zip(df["path"], df["y"])), P.EVAL_TF),
                                     batch_size=128, num_workers=6)
    dev = P.device()
    for cond in conditions():
        path = OUT2 / f"feats_{cond}.npz"
        if path.exists():
            print("skip", cond); continue
        m = build(cond).eval().to(dev)
        feats = {s: [] for s in STAGES + EXTRA}
        t0 = time.time()
        for x, _ in dl:
            for s, f in stage_features(m, x.to(dev)).items():
                feats[s].append(f.cpu())
        np.savez(path, **{s: torch.cat(v).numpy() for s, v in feats.items()}, y=df["y"].values)
        print(cond, "extracted in", round(time.time() - t0), "s", flush=True)


# ---------------------------------------------------------------- splits and shots
def run_job(cond, r, sp, split, ks, repeats):
    import warnings
    warnings.filterwarnings("ignore")
    F = np.load(OUT2 / f"feats_{cond}.npz")
    y = F["y"]
    X, dims = readout(F, r)
    res = {}
    for k in ks:
        val_ba, test_pred = [], []
        for idx in split["shots"][k][:repeats]:
            pv, pt = fit_predict(X, y, idx, [split["val"], split["te"]], dims)
            val_ba.append(balanced_acc(pv, y[split["val"]]))
            test_pred.append(pt.astype(np.int8))
        res[k] = dict(val_ba=np.array(val_ba), test_pred=np.stack(test_pred))
    return cond, r, sp, res


def evaluate(smoke=False):
    from joblib import Parallel, delayed
    df = P.ham_table()
    splits = make_splits(df)
    conds = ["imagenet", "plant_s0"] if smoke else conditions()
    sps = SPLITS[:1] if smoke else SPLITS
    ks, reps = (KS[:1], 2) if smoke else (KS, REPEATS)
    jobs = [(c, r, sp) for c in conds for r in READOUTS for sp in sps]
    print(len(jobs), "jobs", flush=True)
    t0 = time.time()
    out = Parallel(n_jobs=8, verbose=5)(delayed(run_job)(c, r, sp, splits[sp], ks, reps) for c, r, sp in jobs)
    store = {}
    for cond, r, sp, res in out:
        for k, d in res.items():
            store[f"{cond}|{r}|{sp}|{k}|val_ba"] = d["val_ba"]
            store[f"{cond}|{r}|{sp}|{k}|test_pred"] = d["test_pred"]
    for sp in sps:
        store[f"split|{sp}|te"] = splits[sp]["te"]
    np.savez_compressed(OUT2 / ("preds_smoke.npz" if smoke else "preds.npz"), **store)
    print("evaluated in", round(time.time() - t0), "s", flush=True)
    if not smoke:
        summarize()


# ---------------------------------------------------------------- summary
def summarize():
    df = P.ham_table()
    y_all, lesion_all = df["y"].values, df["lesion_id"].values
    S = np.load(OUT2 / "preds.npz")
    rng = np.random.RandomState(0)
    nc = len(P.HAM_CLASSES)

    te = {sp: S[f"split|{sp}|te"] for sp in SPLITS}
    yte = {sp: y_all[te[sp]] for sp in SPLITS}
    lesion_idx = {sp: pd.factorize(lesion_all[te[sp]])[0] for sp in SPLITS}

    def members(fam):
        return ["imagenet"] if fam == "imagenet" else [f"{fam}_s{t}" for t in SEEDS]

    def chosen(cond, sp, k):
        return max(READOUTS, key=lambda r: S[f"{cond}|{r}|{sp}|{k}|val_ba"].mean())

    def correct(cond, sp, k, mode):
        """Mean over repeats of per-image correctness, at a fixed readout or the val-chosen one."""
        r = chosen(cond, sp, k) if mode == "best" else mode
        return (S[f"{cond}|{r}|{sp}|{k}|test_pred"] == yte[sp][None]).mean(0)

    def wba(cbar, sp, w):
        yy = yte[sp]
        return np.mean([(cbar * w)[yy == c].sum() / w[yy == c].sum() for c in range(nc)])

    def cond_for(fam, t):
        return "imagenet" if fam == "imagenet" else f"{fam}_s{t}"

    # Precompute correctness vectors for every (family, seed, split, k, mode).
    modes = READOUTS + ["best"]
    CB = {(fam, t, sp, k, m): correct(cond_for(fam, t), sp, k, m)
          for fam in FAMILIES for t in SEEDS for sp in SPLITS for k in KS for m in modes}

    arch_name = "ResNet-50" if ARCH == "resnet50" else "ViT-S/16 (DeiT-S)"
    ctrl_name = ("BatchNorm statistics" if ARCH == "resnet50"
                 else "LayerNorm affine weight/bias (norm1/norm2 of blocks 7-12)")
    lines = [f"Leaves to Lesions -- corrected pilot ({arch_name}, supervised ImageNet-1k).",
             f"{len(SEEDS)} training seeds x {len(SPLITS)} lesion-grouped splits x {REPEATS} shot draws. "
             f"Balanced accuracy (%) on each split's test set; chance = {100 / nc:.1f}%.",
             f"{CTRL}<source> = ImageNet weights + the source run's {ctrl_name}" + (
                 " in the trained layers." if ARCH == "resnet50" else
                 "; LayerNorm stores no data statistics, so this swaps learned parameters that barely move in "
                 "training -- exploratory only, not a counterpart of the ResNet BN-statistics control."),
             f"'best' = readout ({', '.join(STAGES + EXTRA)} or {'+'.join(STAGES)}) chosen per condition, split and k on a "
             "lesion-grouped validation set carved from the training pool (never the test set).",
             "CIs: 95% hierarchical bootstrap over training seeds, splits and test lesions "
             f"({N_BOOT} resamples; seed and split effects inflated by sqrt(n/(n-1)); with only "
             f"{len(SEEDS)} seeds the CIs are approximate).",
             "Exploratory: most HAM10000 lesions were in some test set of the first pilot's audit.\n"]

    # Table 1: mean balanced accuracy.
    rows = []
    for fam in FAMILIES:
        for k in KS:
            row = dict(family=fam, k=k)
            for m in modes:
                row[m] = 100 * np.mean([wba(CB[fam, t, sp, k, m], sp, np.ones(len(te[sp])))
                                        for t in SEEDS for sp in SPLITS])
            picks = [chosen(cond_for(fam, t), sp, k) for t in (SEEDS if fam != "imagenet" else [0]) for sp in SPLITS]
            row["picked"] = ", ".join(f"{r}:{picks.count(r)}" for r in READOUTS if picks.count(r))
            rows.append(row)
    t1 = pd.DataFrame(rows)
    lines.append("Mean balanced accuracy (%) by readout:\n")
    lines.append(t1.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    # Training-seed spread.
    lines.append("\nTraining-seed spread (SD across seeds of the split-averaged score, points):\n")
    spread = []
    for fam in FAMILIES[1:]:
        for k in KS:
            for m in [LAST, "best"] + EXTRA:
                per_seed = [100 * np.mean([wba(CB[fam, t, sp, k, m], sp, np.ones(len(te[sp]))) for sp in SPLITS])
                            for t in SEEDS]
                spread.append(dict(family=fam, k=k, readout=m, seeds=" / ".join(f"{v:.1f}" for v in per_seed),
                                   sd=np.std(per_seed, ddof=1)))
    lines.append(pd.DataFrame(spread).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # Table 2: comparisons with hierarchical bootstrap.
    comps = [("plant", "imagenet"), ("food", "imagenet"), ("plant", "food"),
             (CTRL + "plant", "imagenet"), (CTRL + "food", "imagenet"), ("plant", CTRL + "plant"), ("food", CTRL + "food")]
    comps = [(a, b) for a, b in comps if a in FAMILIES and b in FAMILIES]
    boot_seeds = rng.randint(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))
    boot_splits = rng.randint(0, len(SPLITS), size=(N_BOOT, len(SPLITS)))
    boot_w = {}
    for sp in SPLITS:
        nl = lesion_idx[sp].max() + 1
        draws = rng.randint(0, nl, size=(N_BOOT, nl))
        boot_w[sp] = np.stack([np.bincount(d, minlength=nl)[lesion_idx[sp]] for d in draws]).astype(float)

    Yoh = {sp: np.eye(nc)[yte[sp]] for sp in SPLITS}
    den = {sp: np.einsum("in,nc->ic", boot_w[sp], Yoh[sp]) for sp in SPLITS}
    Ct = np.stack([np.bincount(r, minlength=len(SEEDS)) for r in boot_seeds]).astype(float)
    Cs = np.stack([np.bincount(r, minlength=len(SPLITS)) for r in boot_splits]).astype(float)

    def boot_gain(a, b, k, m):
        """Vectorised hierarchical bootstrap of the mean paired gain. Seed and split main effects are
        inflated by sqrt(n/(n-1)) so that resampling 3 seeds / 5 splits does not understate their variance."""
        nt, ns = len(SEEDS), len(SPLITS)
        G = np.empty((N_BOOT, nt, ns))
        for si, sp in enumerate(SPLITS):
            for ti, t in enumerate(SEEDS):
                d = CB[a, t, sp, k, m] - CB[b, t, sp, k, m]
                G[:, ti, si] = (np.einsum("in,nc->ic", boot_w[sp] * d, Yoh[sp]) / den[sp]).mean(1)
        gm = G.mean((1, 2), keepdims=True)
        rt, cs = G.mean(2, keepdims=True) - gm, G.mean(1, keepdims=True) - gm
        G = G + (np.sqrt(nt / (nt - 1)) - 1) * rt + (np.sqrt(ns / (ns - 1)) - 1) * cs
        return np.einsum("it,its,is->i", Ct, G, Cs) / (nt * ns)

    rows = []
    ones = lambda sp: np.ones(len(te[sp]))
    for a, b in comps:
        for k in KS:
            for m in ["best", LAST] + EXTRA:
                cells = [wba(CB[a, t, sp, k, m], sp, ones(sp)) - wba(CB[b, t, sp, k, m], sp, ones(sp))
                         for t in SEEDS for sp in SPLITS]
                lo, hi = np.nanpercentile(boot_gain(a, b, k, m), [2.5, 97.5])
                ns = len(SPLITS)
                rows.append(dict(comparison=f"{a} - {b}", k=k, readout=m, gain=100 * np.mean(cells),
                                 ci=f"[{100 * lo:+.1f}, {100 * hi:+.1f}]",
                                 per_seed=" / ".join(f"{100 * np.mean(cells[i * ns:(i + 1) * ns]):+.1f}"
                                                     for i in range(len(SEEDS))),
                                 cells_positive=f"{sum(c > 0 for c in cells)}/{len(cells)} (ties {sum(c == 0 for c in cells)})"))
    lines.append("\nPaired gains (points of balanced accuracy):\n")
    lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.1f}"))

    # Table 3: per-class recall change, plant vs imagenet, best readout.
    lines.append("\nPer-class recall change, plant - imagenet (points; best readout; mean over seeds x splits):\n")
    rows = []
    for k in KS:
        d = np.zeros(nc)
        for t in SEEDS:
            for sp in SPLITS:
                for c in range(nc):
                    msk = yte[sp] == c
                    d[c] += CB["plant", t, sp, k, "best"][msk].mean() - CB["imagenet", t, sp, k, "best"][msk].mean()
        d = 100 * d / (len(SEEDS) * len(SPLITS))
        rows.append(dict(k=k, **{c: d[i] for i, c in enumerate(P.HAM_CLASSES)},
                         **{"MEL+BKL+BCC contribution (pts)": d[[0, 4, 2]].sum() / nc,
                            "BA gain (pts)": d.sum() / nc}))
    lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.1f}"))

    # Training logs.
    lines.append("\nSource training (final-epoch train accuracy; epoch where it first reached 99%):\n")
    for s in SOURCES:
        for t in SEEDS:
            log = json.load(open(OUT2 / f"train_{s}_s{t}.json"))["log"]
            first = next((e["epoch"] for e in log if e["train_acc"] >= 0.99), None)
            lines.append(f"  {s} seed {t}: {100 * log[-1]['train_acc']:.1f}%  (>=99% at epoch {first})")

    txt = "\n".join(lines)
    (OUT2 / "summary.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
_ARCH_B = "rn50_sup" if ARCH == "resnet50" else "vits_sup"      # the screen's name for this network


def make_splits(df):
    """HAM10000's splits and shots with this module's splits, k values and draws."""
    return _SP.make_splits(df["y"].values, df["lesion_id"].values, len(P.HAM_CLASSES), SPLITS, KS, REPEATS,
                           P.TEST_FRAC)


def readout(F, r):
    return _H.readout(F, r, _ARCH_B)


def stage_features(m, x):
    return _B.stage_features(_ARCH_B, m, x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "extract", "evaluate", "summarize"])
    ap.add_argument("--source", choices=SOURCES)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.step == "train":
        assert ARCH == "deit_s", "ResNet-50 runs are trained with first_pilot.train(..., out_dir=OUT2)"
        train_vit(a.source, a.seed)
    else:
        {"extract": extract, "evaluate": lambda: evaluate(a.smoke), "summarize": summarize}[a.step]()
