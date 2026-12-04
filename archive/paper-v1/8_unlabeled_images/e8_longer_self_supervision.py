"""Do plants still beat unlabeled skin when DINO's self-supervision gets 5 and 20 times the steps?

The tests and decision rules were fixed before any run. DINO ViT-S with
6 seeds, and the unlabeled-skin recipe of e8_unlabeled_skin.py, only longer. Scoring is shared with the label-swap
test on DINOv2 (3_what_carries_the_gain/e3_label_swaps_dinov2.py).

Steps (SLURM jobs in longleaf/8_unlabeled_images/longer_self_supervision/):
  train --task i   unlabeled skin for 4,200 or 16,800 steps, one seed (GPU; i in 0-11)
  features         the new networks on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             correctness of every network here on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  summarize        -> pilot/out_s29/summary.txt (CPU)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402
import e8_unlabeled_skin as S26    # noqa: E402
import e3_label_swaps_dinov2 as S28    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s29"
SEEDS = S22.SEEDS
B = "vits_dino"
STEPS = {"skin_x5": 5 * S26.STEPS, "skin_x20": 20 * S26.STEPS}
RUNS = list(itertools.product(STEPS, SEEDS))
NETS = {B: ["imagenet", "plant_disease2", "skin", *STEPS]}
NAMES = {(B, "imagenet"): "ImageNet only", (B, "plant_disease2"): "Plants alone (840 steps)",
         (B, "skin"): "Unlabeled skin, 840 steps", (B, "skin_x5"): "Unlabeled skin, 4,200 steps",
         (B, "skin_x20"): "Unlabeled skin, 16,800 steps"}
COMPS = [((B, "skin_x20"), (B, "skin")),                    # T1
         ((B, "plant_disease2"), (B, "skin_x20")),          # T2
         ((B, "skin"), (B, "imagenet")),
         ((B, "skin_x5"), (B, "imagenet")),
         ((B, "skin_x20"), (B, "imagenet")),
         ((B, "skin_x20"), (B, "skin_x5")),
         ((B, "plant_disease2"), (B, "skin_x5")),
         ((B, "plant_disease2"), (B, "imagenet"))]


def summarize():
    order, levels, gains, get = S28.score(NETS, NAMES, COMPS, OUT)
    t1, t2 = (bool(get(*c).lo > 0) for c in COMPS[:2])
    rules = pd.DataFrame([dict(rule="T1", test="16,800 steps of self-supervision beat 840", holds=t1),
                          dict(rule="T2", test="plants alone beat 16,800 steps of self-supervision", holds=t2)])
    reading = ("Plants beat unlabeled skin on ISIC even when self-supervision gets 20 times the steps"
               + (", although the longer run helps." if t1 else ".") if t2 else
               "Longer self-supervision closes the gap: the paper should no longer say plants beat unlabeled skin."
               if t1 else
               "Longer self-supervision does not help this recipe, and plants are not clearly better: no winner.")
    rows = []
    for arm, t in RUNS:
        j = json.load(open(S1.OUT / B / "ckpt" / f"{arm}_s{t}.json"))
        rows.append(dict(network=NAMES[B, arm], seed=t, steps=j["steps"], collapsed=j["collapsed"],
                         **{k: j["log"][-1][k] for k in ("loss_ssl", "entropy_ratio", "top_prototype")}))
    ssl = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    ssl.to_csv(OUT / "self_supervision.csv", index=False)
    extra = ["Self-supervision at the end of each run (mean over seeds; collapsed runs counted):\n",
             ssl.groupby("network")[["loss_ssl", "entropy_ratio", "top_prototype", "collapsed"]]
             .agg({"loss_ssl": "mean", "entropy_ratio": "mean", "top_prototype": "mean", "collapsed": "sum"})
             .round(4).to_string(), ""]
    S28.report(OUT, "Leaves to Lesions -- longer self-supervision on unlabeled skin (DINO ViT-S; tests fixed in "
               "pilot/8_unlabeled_images/plan_longer_self_supervision.md before any run). HAM10000 is shown but not used for the predictions: the skin "
               "networks saw its images.", order, levels, gains, NAMES, COMPS, rules, reading, extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "features", "evaluate", "skin", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    S22.NETS, S22.OUT = NETS, OUT
    old = {(B, "imagenet")} | {(B, f"{f}_s{t}") for f in ("plant_disease2", "skin") for t in SEEDS}
    if a.step == "train":
        arm, seed = RUNS[a.task]
        S26.train_ssl(arm, seed, steps=STEPS[arm])
    elif a.step == "features":
        S28.features(NETS, old)
    elif a.step == "evaluate":
        S28.evaluate(NETS, old)
    else:
        {"skin": S22.skin, "summarize": summarize}[a.step]()
