"""Does the task, not the texture, carry the plant gain on DINOv2 ViT-B, the network with the largest gain?

The label-swap tests and their decision rules were fixed before any run.
Few-shot evaluation is frozen, at 224 px, and scored as in the stronger-networks comparison (e7_stronger_networks.py).
score() and report() are shared with e8_longer_self_supervision.py and e7_panderm.py.

Steps (SLURM jobs in longleaf/3_what_carries_the_gain/label_swaps_dinov2/):
  train --task i   DINOv2 ViT-B on PlantVillage species-only, PlantVillage healthy vs diseased, or Food-101, one seed
                   (GPU, i in 0-17)
  features         the new networks on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             correctness of every DINOv2 ViT-B network here on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  summarize        -> pilot/out_s28/summary.txt (CPU)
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

OUT = P.ROOT / "pilot" / "out_s28"
SEEDS = S22.SEEDS
B = "vitb_dinov2"
NEW = ["plant_species", "plant_disease2", "food"]
RUNS = list(itertools.product(NEW, SEEDS))
NETS = {B: ["imagenet", "plant"] + NEW}
NAMES = {(B, "imagenet"): "DINOv2 ViT-B", (B, "plant"): "PlantVillage, 38 classes",
         (B, "plant_species"): "PlantVillage, species only", (B, "plant_disease2"): "PlantVillage, healthy vs diseased",
         (B, "food"): "Food-101"}
COMPS = [((B, "plant"), (B, "food")),                       # L1
         ((B, "plant"), (B, "plant_species")),              # L2
         ((B, "plant_disease2"), (B, "plant_species")),     # L3
         ((B, "plant"), (B, "imagenet")),
         ((B, "plant_disease2"), (B, "imagenet")),
         ((B, "plant_species"), (B, "imagenet")),
         ((B, "food"), (B, "imagenet")),
         ((B, "plant_disease2"), (B, "plant")),
         ((B, "plant_disease2"), (B, "food"))]
LABEL = {"ham": "HAM10000", "isic_test": "ISIC 2018 test", "pad_ufes20": "PAD-UFES-20", "hiba_derm": "HIBA"}


def new_conds(nets, old):
    """The conditions of nets that earlier experiments have not scored yet."""
    return {b: [c for c in S22.conds(b) if (b, c) not in old] for b in nets}


def features(nets, old):
    for b, cs in new_conds(nets, old).items():
        for t in ["ham", "isic_test"] + S22.SKIN_TESTS if cs else []:
            S4.extract_conditions(b, t, cs)


def evaluate(nets, old):
    for b, cs in new_conds(nets, old).items():
        if cs:
            S4.evaluate_conditions(b, "ham", cs)
            S4.external(b, cs)


def score(nets, names, comps, out, extra=None):
    """Balanced accuracy and paired differences on ISIC, HAM10000, PAD-UFES-20 and HIBA, as in e7_clip_monet_plants.py.
    extra(t, ks) adds correctness computed elsewhere (e.g. combined networks), keyed as S22._get expects."""
    import e6_other_lesion_targets as G
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    add = extra or (lambda t, ks: {})
    ham, isic = {}, {}
    for b in nets:
        for c in S22.conds(b):
            ham[b, c] = S22.correct_ham(b, c, yte)
            E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
            isic[b, c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"ISIC 2018 test": ({**isic, **add("isic_test", S1.KS)}, S4._boot_ext(len(ye), ye, SEEDS),
                                {sp: ye for sp in S1.SPLITS}, S1.KS),
             "HAM10000": ({**ham, **add("ham", S1.KS)},
                          S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7, SEEDS),
                          yte, S1.KS)}
    for t in S22.SKIN_TESTS:
        Z = np.load(out / f"correct_{t}.npz")
        yt = {sp: Z[f"y|{sp}"] for sp in S1.SPLITS}
        C = {(b, c): {(sp, k): Z[f"{b}|{c}|{sp}|{k}"] for sp in S1.SPLITS for k in G.KS}
             for b in nets for c in S22.conds(b)}
        nc = int(max(v.max() for v in yt.values())) + 1
        tests[LABEL[t]] = ({**C, **add(t, G.KS)}, S4.BootS(yt, {sp: Z[f"g|{sp}"] for sp in S1.SPLITS}, nc, SEEDS),
                           yt, G.KS)
    nclass = lambda yt: int(max(v.max() for v in yt.values())) + 1
    levels = pd.DataFrame([dict(network=names[x], test=test, ba=S22._ba(C, x, yt, nclass(yt), ks))
                           for test, (C, _, yt, ks) in tests.items() for x in names])
    gains = pd.DataFrame([dict(comparison=f"{names[a]} - {names[b]}", test=test, **S22._cmp(Bx, C, a, b, ks))
                          for a, b in comps for test, (C, Bx, _, ks) in tests.items()])
    get = lambda a, b: gains[(gains.comparison == f"{names[a]} - {names[b]}")
                             & (gains.test == "ISIC 2018 test")].iloc[0]
    return list(tests), levels, gains, get


def report(out, title, order, levels, gains, names, comps, rules, reading, extra=()):
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules)]:
        df.to_csv(out / f"{name}.csv", index=False)
    gains = gains.assign(txt=[f"{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] {r.cells}" for r in gains.itertuples()])
    L = [title, "",
         "Balanced accuracy (%), mean over k (ISIC and HAM10000 k = 5/20/50; PAD-UFES-20 and HIBA k = 5/20):\n",
         levels.pivot(index="network", columns="test", values="ba").reindex(list(names.values()))[order].round(1)
         .to_string(), "", *extra,
         "Paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{names[a]} - {names[b]}" for a, b in comps])[order].to_string(), "",
         "Pre-registered predictions (ISIC 2018 test):\n", rules.set_index("rule").to_string(), "",
         "Reading: " + reading]
    txt = "\n".join(L)
    (out / "summary.txt").write_text(txt)
    print(txt)


def learnability(b, runs):
    rows = []
    for s, t in runs:
        j = json.load(open(S1.OUT / b / "ckpt" / f"{s}_s{t}.json"))
        rows.append(dict(source=s, seed=t, train_acc=j["log"][-1]["train_acc"], heldout_ba=j.get("heldout_ba")))
    return pd.DataFrame(rows)


def summarize():
    order, levels, gains, get = score(NETS, NAMES, COMPS, OUT)
    l1, l2, l3 = (bool(get(*c).lo > 0) for c in COMPS[:3])
    rules = pd.DataFrame([dict(rule="L1", test="PlantVillage (38 classes) beats Food-101", holds=l1),
                          dict(rule="L2", test="PlantVillage (38 classes) beats species-only labels", holds=l2),
                          dict(rule="L3", test="healthy-vs-diseased labels beat species-only labels", holds=l3)])
    reading = ("The task-not-texture result replicates on DINOv2 ViT-B: the disease labels, not the plant images or "
               "supervised training as such, carry the gain." if l1 and l2 and l3 else
               "Plants beat generic training on DINOv2 ViT-B, but the disease labels are not what carries the gain "
               "here." if l1 else
               "On DINOv2 ViT-B, generic supervised training helps about as much as plants; the plant-specific part of "
               "the claim rests on DINO ViT-S.")
    learn = learnability(B, RUNS)
    extra = ["Training on the sources (final training accuracy; held-out balanced accuracy where the source has one):\n",
             learn.groupby("source")[["train_acc", "heldout_ba"]].mean().round(3).to_string(), ""]
    report(OUT, "Leaves to Lesions -- label swaps on DINOv2 ViT-B (frozen, 224 px; tests fixed in pilot/3_what_carries_the_gain/plan_label_swaps_dinov2.md "
           "before any run).", order, levels, gains, NAMES, COMPS, rules, reading, extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "features", "evaluate", "skin", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    S22.NETS, S22.OUT = NETS, OUT                  # so S22's conds() and PAD-UFES-20 / HIBA step use these nets
    old = {(B, "imagenet")} | {(B, f"plant_s{t}") for t in SEEDS}
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "features":
        features(NETS, old)
    elif a.step == "evaluate":
        evaluate(NETS, old)
    else:
        {"skin": S22.skin, "summarize": summarize}[a.step]()
