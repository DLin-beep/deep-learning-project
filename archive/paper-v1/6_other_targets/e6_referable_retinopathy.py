"""Tests whether the null result on retinal grading comes from the task, by recasting DDR as referable retinopathy.

The tests and decision rules were fixed before any run. Nothing is trained.
The existing DDR features are reused, with DDR's grades relabeled as referable (2-4) vs not (0-1), and as any DR (1-4)
vs none. score_npz() is shared with e6_task_by_domain.py and e5_synthetic_defects.py.
Steps (SLURM jobs in longleaf/6_other_targets/referable_retinopathy/):
  evaluate    few-shot correctness on both binary tasks, k = 5 / 20 / 50 (CPU)
  summarize   -> pilot/out_s32/summary.txt (CPU)
"""
import argparse
import itertools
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

OUT = P.ROOT / "pilot" / "out_s32"
SEEDS = S22.SEEDS
KS = [5, 20, 50]
NETS = {"vits_dino": ["imagenet", "plant", "plant_disease2", "plant_species", "food"],
        "vitb_dinov2": ["imagenet", "plant"], "vitl_clip": ["imagenet", "plant"], "vitl_monet": ["imagenet", "plant"]}
TASKS = {"referable": lambda grade: (grade >= 2).astype(int), "any_dr": lambda grade: (grade >= 1).astype(int)}
NAMES = {("vits_dino", "imagenet"): "DINO ViT-S", ("vits_dino", "plant"): "DINO ViT-S + PlantVillage 38 classes",
         ("vits_dino", "plant_disease2"): "DINO ViT-S + healthy vs diseased",
         ("vits_dino", "plant_species"): "DINO ViT-S + species only", ("vits_dino", "food"): "DINO ViT-S + Food-101",
         ("vitb_dinov2", "imagenet"): "DINOv2 ViT-B", ("vitb_dinov2", "plant"): "DINOv2 ViT-B + PlantVillage",
         ("vitl_clip", "imagenet"): "CLIP ViT-L", ("vitl_clip", "plant"): "CLIP ViT-L + PlantVillage",
         ("vitl_monet", "imagenet"): "MONET", ("vitl_monet", "plant"): "MONET + PlantVillage"}
COMPS = [(("vits_dino", "plant_disease2"), ("vits_dino", "imagenet")),        # R1
         (("vits_dino", "plant_disease2"), ("vits_dino", "food")),            # R2
         (("vitb_dinov2", "plant"), ("vitb_dinov2", "imagenet")),             # R3
         (("vits_dino", "plant"), ("vits_dino", "imagenet")),
         (("vits_dino", "plant_species"), ("vits_dino", "imagenet")),
         (("vits_dino", "food"), ("vits_dino", "imagenet")),
         (("vits_dino", "plant_disease2"), ("vits_dino", "plant_species")),
         (("vitl_clip", "plant"), ("vitl_clip", "imagenet")),
         (("vitl_monet", "plant"), ("vitl_monet", "imagenet"))]


def correctness(feats, y, groups, nets, nc, ks, out):
    """Few-shot correctness at the readout chosen on validation, saved as e7_stronger_networks.skin() saves it."""
    from joblib import Parallel, delayed
    S1.KS = ks                                       # make_splits draws shots for these k
    splits = S1.make_splits(y, groups, nc)
    jobs = [(b, c, r) for b in nets for c in S22.conds(b) for r in S1.readouts(b)]
    res = {}
    for (b, c, r), (_, rr) in zip(jobs, Parallel(n_jobs=S1.cpus(), verbose=2)(
            delayed(S1._eval_job)(feats(b, c), b, c, r, splits, y, nc, ks) for b, c, r in jobs)):
        res.setdefault((b, c), {}).update(rr)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    arr = {}
    for (b, c), S in res.items():
        for sp, k in itertools.product(S1.SPLITS, ks):
            r = max(S1.readouts(b), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
            arr[f"{b}|{c}|{sp}|{k}"] = S[f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arr, **{f"y|{sp}": yte[sp] for sp in S1.SPLITS},
                        **{f"g|{sp}": pd.factorize(groups[splits[sp]["te"]])[0] for sp in S1.SPLITS})


def score_npz(path, nets, names, comps, ks):
    """Balanced accuracy and paired differences (hierarchical bootstrap) from a saved correctness file."""
    Z = np.load(path)
    yt = {sp: Z[f"y|{sp}"] for sp in S1.SPLITS}
    C = {(b, c): {(sp, k): Z[f"{b}|{c}|{sp}|{k}"] for sp in S1.SPLITS for k in ks}
         for b in nets for c in S22.conds(b) if f"{b}|{c}|0|{ks[0]}" in Z}
    nc = int(max(v.max() for v in yt.values())) + 1
    Bx = S4.BootS(yt, {sp: Z[f"g|{sp}"] for sp in S1.SPLITS}, nc, SEEDS)
    levels = {x: S22._ba(C, x, yt, nc, ks) for x in names
              if (x[0], x[1] if x[1] == "imagenet" else f"{x[1]}_s0") in C}
    gains = {(a, b): S22._cmp(Bx, C, a, b, ks) for a, b in comps}
    return levels, gains


def txt(g):
    return f"{g['gain']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}] {g['cells']}"


def evaluate():
    tab, _ = S1.load_target("ddr")
    grade, groups = tab["y"].values, tab["group"].values
    for task, f in TASKS.items():
        correctness(lambda b, c: S1.OUT / b / "ddr" / f"feats_{c}.npz", f(grade), groups, NETS, 2, KS,
                    OUT / f"correct_{task}.npz")


def summarize():
    rows, levels = [], []
    for task in TASKS:
        lv, gn = score_npz(OUT / f"correct_{task}.npz", NETS, NAMES, COMPS, KS)
        levels += [dict(task=task, network=NAMES[x], ba=v) for x, v in lv.items()]
        rows += [dict(task=task, comparison=f"{NAMES[a]} - {NAMES[b]}", **g) for (a, b), g in gn.items()]
    gains, levels = pd.DataFrame(rows), pd.DataFrame(levels)
    ref = gains[gains.task == "referable"].reset_index(drop=True)
    rules = pd.DataFrame([dict(rule=f"R{i + 1}", test=t, holds=bool(ref.lo.iloc[i] > 0)) for i, t in enumerate([
        "DINO ViT-S, healthy vs diseased beats ImageNet only", "DINO ViT-S, healthy vs diseased beats Food-101",
        "PlantVillage training improves DINOv2 ViT-B"])])
    r1, r2 = rules.holds.iloc[0], rules.holds.iloc[1]
    reading = ("The retina null result came from the grading task: framed as 'is something wrong', retina images "
               "benefit too." if r1 and r2 else
               "Plants help referable DR, but no more than Food-101: a generic training effect, not the task."
               if r1 else
               "The barrier is the image (small or scattered lesions), not the task framing; the mechanism claim "
               "narrows to single, focal lesions.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    gains["txt"] = [txt(r) for r in gains.to_dict("records")]
    L = ["Leaves to Lesions -- referable diabetic retinopathy (DDR relabeled; tests fixed in pilot/6_other_targets/plan_referable_retinopathy.md "
         "before any run).", "",
         "Balanced accuracy (%), mean over k = 5/20/50:\n",
         levels.pivot(index="network", columns="task", values="ba").reindex(list(NAMES.values())).round(1).to_string(),
         "", "Paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="task", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS]).to_string(), "",
         "Pre-registered predictions (referable DR):\n", rules.set_index("rule").to_string(), "",
         "Reading: " + reading]
    (OUT / "summary.txt").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["evaluate", "summarize"])
    a = ap.parse_args()
    S22.NETS = NETS
    {"evaluate": evaluate, "summarize": summarize}[a.step]()
