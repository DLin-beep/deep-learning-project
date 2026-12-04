"""Does the DINO ViT-S result replicate in a second DINO network (stage 6)?

The screen's one robust gain (stage 1, e1_screen.py), +2.1 points from PlantVillage on HAM10000 with DINO ViT-S/16
and specific to plants, is tested in DINO ViT-B/16. It has the same self-supervised method and data, and about 4x
the parameters.
PlantVillage and Food-101 source runs (3 seeds each) use the screen's recipe unchanged (blocks 7-12 + final norm +
head, 10 epochs on 5,400 images). Evaluation is the screen's (frozen features, all three targets, readout chosen on
validation), plus the held-out ISIC 2018 test set of the credibility checks (stage 4, e2_credibility.py).

With S6_BACKBONE=vits_dinov2 the same steps run for DINOv2 ViT-S/14, a second self-supervised ViT family, and the
outputs carry the backbone in their names. Its "imagenet" condition is the LVD-142M checkpoint without source
training.

Steps (SLURM jobs in longleaf/2_is_the_gain_real/second_dino/; the checkpoint download is in the train job):
  train --task i         source runs (GPU; i in 0-5)
  extract                features of every condition on HAM10000, DDR, ChestX-ray14 and the ISIC 2018 test set (GPU)
  evaluate --task i      few-shot predictions, one target per task (CPU; i in 0-2)
  external               HAM10000-trained classifiers -> ISIC 2018 test set (CPU)
  summarize              -> pilot/out_s6/summary.txt (CPU)
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P    # noqa: E402
import e1_screen as S1  # noqa: E402
import e2_credibility as S4  # noqa: E402

OUT = P.ROOT / "pilot" / "out_s6"
B6 = os.environ.get("S6_BACKBONE", "vitb_dino")
TAG = "" if B6 == "vitb_dino" else f"_{B6}"           # output-name suffix for backbones other than the first
SOURCES6 = ["plant", "food"]


def conditions():
    return ["imagenet"] + [f"{s}_s{t}" for s in SOURCES6 for t in S1.SEEDS]


def train(i):
    s, t = list(itertools.product(SOURCES6, S1.SEEDS))[i]
    S1.train(B6, s, t)


def extract():
    for t in S1.TARGETS + ["isic_test"]:
        S4.extract_conditions(B6, t, conditions())


# ---------------------------------------------------------------- summary
def target_gains(t):
    """Source minus ImageNet and PlantVillage minus Food-101 for one target, per k and mean over k.

    Both are taken at the readout chosen on validation and at the last block's patch mean."""
    tab, _ = S1.load_target(t)
    y, g, nc = tab["y"].values, tab["group"].values, S1.n_classes(t)
    d = S1.OUT / B6 / t
    S = {c: np.load(d / f"preds_{c}.npz") for c in conditions()}
    te = {sp: S["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
    yte = {sp: y[te[sp]] for sp in S1.SPLITS}
    B = S1.Boot(yte, {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}, nc)

    def cb(c, sp, k, mode):
        r = max(S1.readouts(B6), key=lambda r: S[c][f"{r}|{sp}|{k}|val_ba"].mean()) if mode == "best" else mode
        return (S[c][f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]).mean(0)

    rows, acc = [], []
    for mode in ["best", S1.last(B6)]:
        for fam in ["imagenet"] + SOURCES6:
            cs = ["imagenet"] if fam == "imagenet" else [f"{fam}_s{t_}" for t_ in S1.SEEDS]
            for k in S1.KS:
                acc.append(dict(target=t, readout=mode, family=fam, k=k,
                                ba=100 * np.mean([B.ba(cb(c, sp, k, mode), sp) for c in cs for sp in S1.SPLITS])))
        for a, c0 in [("plant", "imagenet"), ("food", "imagenet"), ("plant", "food")]:
            for k in S1.KS + ["mean"]:
                ks = S1.KS if k == "mean" else [k]
                gg, lo, hi, cells = B.gain(lambda t_, sp: np.mean(
                    [cb(f"{a}_s{t_}", sp, kk, mode) - cb(c0 if c0 == "imagenet" else f"{c0}_s{t_}", sp, kk, mode)
                     for kk in ks], 0))
                rows.append(dict(target=t, readout=mode, comparison=f"{a} - {c0}", k=k, gain=100 * gg, lo=100 * lo,
                                 hi=100 * hi, cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    return rows, acc


def external_gains():
    tab, _ = S4.load_isic("isic_test")
    ye = tab["y"].values
    d = S4.OUT / B6 / "isic_test"
    E = {c: np.load(d / f"ext_{c}.npz") for c in conditions()}
    B = S4._boot_ext(len(ye), ye, S1.SEEDS)
    rows = []
    for mode in ["best", S1.last(B6)]:
        cb = lambda c, sp: np.mean([(E[c][f"{mode}|{sp}|{k}"] == ye[None]).mean(0) for k in S1.KS], 0)
        base = 100 * np.mean([B.ba(cb("imagenet", sp), sp) for sp in S1.SPLITS])
        for a, c0 in [("plant", "imagenet"), ("food", "imagenet"), ("plant", "food")]:
            gg, lo, hi, cells = B.gain(lambda t_, sp: cb(f"{a}_s{t_}", sp) - cb(c0 if c0 == "imagenet" else f"{c0}_s{t_}", sp))
            rows.append(dict(readout=mode, comparison=f"{a} - {c0}", imagenet_ba=base, gain=100 * gg, lo=100 * lo,
                             hi=100 * hi, cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    return pd.DataFrame(rows)


def summarize():
    OUT.mkdir(parents=True, exist_ok=True)
    L = [f"Leaves to Lesions -- stage 6: {B6} (stage 1 recipe and evaluation; 3 seeds per source).", ""]
    rows, acc = [], []
    for t in S1.TARGETS:
        if all((S1.OUT / B6 / t / f"preds_{c}.npz").exists() for c in conditions()):
            r, a = target_gains(t)
            rows += r; acc += a
    if rows:
        g, a = pd.DataFrame(rows), pd.DataFrame(acc)
        g.to_csv(OUT / f"gains{TAG}.csv", index=False); a.to_csv(OUT / f"accuracy{TAG}.csv", index=False)
        g = g.assign(txt=[f"{r.gain:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] {r.cells_pos}" for r in g.itertuples()])
        L.append("Gain (points, 95% CI over seeds x splits x test groups, cells positive):\n")
        L.append(g.pivot_table(index=["target", "readout", "comparison"], columns="k", values="txt", aggfunc="first")
                 [S1.KS + ["mean"]].to_string())
        L.append("\nBalanced accuracy (%):\n")
        L.append(a.pivot_table(index=["target", "readout", "k"], columns="family", values="ba")
                 [["imagenet"] + SOURCES6].round(1).to_string())
        s1 = S1.OUT / "gains.csv"
        if s1.exists():
            ref = pd.read_csv(s1)
            ref = ref[(ref.backbone == "vits_dino") & (ref.k == "mean") & ref.a.isin(SOURCES6)
                      & ref.b.isin(["imagenet", "food"]) & ref.readout.isin(["best", "b12"])]
            L.append("\nFor comparison, DINO ViT-S/16 in stage 1 (mean over k):\n")
            L.append(ref.assign(comparison=ref.a + " - " + ref.b)[["target", "readout", "comparison", "gain", "lo", "hi",
                                                                     "cells_pos"]].round(2).to_string(index=False))
    if all((S4.OUT / B6 / "isic_test" / f"ext_{c}.npz").exists() for c in conditions()):
        ext = external_gains()
        ext.to_csv(OUT / f"external{TAG}.csv", index=False)
        L.append("\nISIC 2018 Task 3 test set (classifiers trained on HAM10000 shots; mean over k):\n")
        L.append(ext.round(2).to_string(index=False))
    txt = "\n".join(L)
    (OUT / f"summary{TAG}.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "extract", "evaluate", "external", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        train(a.task)
    elif a.step == "extract":
        extract()
    elif a.step == "evaluate":
        S4.evaluate_conditions(B6, S1.TARGETS[a.task], conditions())
    elif a.step == "external":
        S4.external(B6)
    else:
        summarize()
