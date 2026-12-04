"""Does plant training help the strongest networks, CLIP ViT-L and MONET?

The tests and decision rules were fixed before any run. Testing is frozen
few-shot at 224 px, as in the stronger-model comparison (e7_stronger_networks.py), whose scoring this reuses.
Steps (SLURM jobs in longleaf/7_stronger_networks/clip_monet_plants/):
  train --task i   CLIP ViT-L or MONET on PlantVillage (38 classes, 5,400 images), one seed (GPU; i in 0-11)
  features         the new networks on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             correctness of every network here on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  summarize        -> pilot/out_s23/summary.txt (CPU)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s23"
SEEDS = S22.SEEDS
NEW = ["vitl_clip", "vitl_monet"]
RUNS = list(itertools.product(NEW, SEEDS))
NETS = {"vitl_clip": ["imagenet", "plant"], "vitl_monet": ["imagenet", "plant"],
        "vitb_dinov2": ["imagenet", "plant"], "vits_dino": ["imagenet", "plant_disease2"]}
NAMES = {("vitl_clip", "imagenet"): "CLIP ViT-L", ("vitl_clip", "plant"): "CLIP ViT-L + PlantVillage",
         ("vitl_monet", "imagenet"): "MONET", ("vitl_monet", "plant"): "MONET + PlantVillage",
         ("vitb_dinov2", "imagenet"): "DINOv2 ViT-B", ("vitb_dinov2", "plant"): "DINOv2 ViT-B + PlantVillage",
         ("vits_dino", "imagenet"): "DINO ViT-S", ("vits_dino", "plant_disease2"): "DINO ViT-S + PlantVillage"}
COMPS = [(("vitl_clip", "plant"), ("vitl_clip", "imagenet")),            # R1
         (("vitl_monet", "plant"), ("vitl_monet", "imagenet")),          # R2
         (("vitl_clip", "plant"), ("vitl_monet", "imagenet")),           # R3
         (("vitl_monet", "plant"), ("vitl_clip", "plant")),
         (("vitl_clip", "plant"), ("vitb_dinov2", "plant"))]
S22.NETS, S22.OUT = NETS, OUT          # the comparison's skin step, for this test's networks


def features():
    for b in NEW:
        for t in ["ham", "isic_test"] + S22.SKIN_TESTS:
            S4.extract_conditions(b, t, [f"plant_s{s}" for s in SEEDS])


def evaluate():
    for b in NEW:
        S4.evaluate_conditions(b, "ham", [f"plant_s{s}" for s in SEEDS])
        S4.external(b, [f"plant_s{s}" for s in SEEDS])


def summarize():
    import e6_other_lesion_targets as G
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    ham, isic = {}, {}
    for b in NETS:
        for c in S22.conds(b):
            ham[b, c] = S22.correct_ham(b, c, yte)
            E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
            isic[b, c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"ISIC 2018 test": (isic, S4._boot_ext(len(ye), ye, SEEDS), {sp: ye for sp in S1.SPLITS}, S1.KS),
             "HAM10000": (ham, S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7,
                                        SEEDS), yte, S1.KS)}
    for t in S22.SKIN_TESTS:
        Z = np.load(OUT / f"correct_{t}.npz")
        yt = {sp: Z[f"y|{sp}"] for sp in S1.SPLITS}
        C = {(b, c): {(sp, k): Z[f"{b}|{c}|{sp}|{k}"] for sp in S1.SPLITS for k in G.KS}
             for b in NETS for c in S22.conds(b)}
        nc = int(max(v.max() for v in yt.values())) + 1
        tests[{"pad_ufes20": "PAD-UFES-20", "hiba_derm": "HIBA"}[t]] = (
            C, S4.BootS(yt, {sp: Z[f"g|{sp}"] for sp in S1.SPLITS}, nc, SEEDS), yt, G.KS)
    nclass = lambda yt: int(max(v.max() for v in yt.values())) + 1
    levels = pd.DataFrame([dict(network=NAMES[x], test=test, ba=S22._ba(C, x, yt, nclass(yt), ks))
                           for test, (C, _, yt, ks) in tests.items() for x in NAMES])
    gains = pd.DataFrame([dict(comparison=f"{NAMES[a]} - {NAMES[b]}", test=test, **S22._cmp(Bx, C, a, b, ks))
                          for a, b in COMPS for test, (C, Bx, _, ks) in tests.items()])
    learn = pd.DataFrame([dict(network=b, seed=t, train_acc=json.load(open(S1.OUT / b / "ckpt" / f"plant_s{t}.json"))
                               ["log"][-1]["train_acc"]) for b, t in RUNS])
    get = lambda a, b: gains[(gains.comparison == f"{NAMES[a]} - {NAMES[b]}") & (gains.test == "ISIC 2018 test")].iloc[0]
    r = [bool(get(*c).lo > 0) for c in COMPS[:3]]
    rules = pd.DataFrame([dict(rule="R1", test="PlantVillage adds to CLIP ViT-L", holds=r[0]),
                          dict(rule="R2", test="PlantVillage adds to MONET", holds=r[1]),
                          dict(rule="R3", test="CLIP ViT-L + PlantVillage beats MONET as it comes", holds=r[2])])
    reading = ("Plant training improves the strongest networks too; it is a practical add-on" +
               (", and it gives the best network tested." if r[2] else ".") if r[0] or r[1] else
               "Plant training helps self-supervised networks (DINO, DINOv2) but not these image-text networks; the "
               "best network is used as it comes.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules), ("learnability", learn)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    gains["txt"] = [f"{x.gain:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}] {x.cells}" for x in gains.itertuples()]
    order = list(tests)
    L = ["Leaves to Lesions -- plant training on the strongest networks (frozen, 224 px; tests fixed in "
         "pilot/7_stronger_networks/plan_clip_monet_plants.md before any run).", "",
         "Balanced accuracy (%), mean over k (ISIC and HAM10000 k = 5/20/50; PAD-UFES-20 and HIBA k = 5/20):\n",
         levels.pivot(index="network", columns="test", values="ba").reindex(list(NAMES.values()))[order].round(1)
         .to_string(), "",
         "Final training accuracy on PlantVillage:\n",
         learn.pivot(index="network", columns="seed", values="train_acc").round(3).to_string(), "",
         "Paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS])[order].to_string(), "",
         "Pre-registered predictions (ISIC 2018 test):\n", rules.set_index("rule").to_string(), "",
         "Reading: " + reading]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "features", "evaluate", "skin", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        S1.train(RUNS[a.task][0], "plant", RUNS[a.task][1])
    else:
        {"features": features, "evaluate": evaluate, "skin": S22.skin, "summarize": summarize}[a.step]()
