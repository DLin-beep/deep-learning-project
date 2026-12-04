"""Does the healthy-vs-diseased PlantVillage source keep its frozen-feature advantage after full fine-tuning?

The source is the one trained in object_control.py. The recipe and runs are those of finetune_all.py, for DINO
ViT-S / HAM10000 (k = 20 / 50, 3 draws x 5 splits, source seeds 0-5). They are compared with the fine-tuned ImageNet,
PlantVillage and Food-101 runs already on disk.

Usage, from the project root:
  python -I experiments/fine_tuning/finetune_disease2.py run --task d (0-2) | summarize
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import source_screen as S1     # noqa: E402
import finetune_all as S2  # noqa: E402
import credibility_checks as S4     # noqa: E402

B, T = S2.EXTRA_CELL
SEEDS = S1.SEEDS + S2.EXTRA_SEEDS
CONDS = [f"plant_disease2_s{t}" for t in SEEDS]
FAMS = ["plant_disease2", "plant", "food"]


def summarize():
    tab, _ = S1.load_target(T)
    y, g = tab["y"].values, tab["group"].values
    runs = S2.OUT / B / T / "runs"
    conds = ["imagenet"] + [f"{f}_s{t}" for f in FAMS for t in SEEDS]
    S = {c: S2.frozen_preds(B, T, c) for c in conds}
    te = {sp: S["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
    yte = {sp: y[te[sp]] for sp in S1.SPLITS}
    Bt = S4.BootS(yte, {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}, 7, SEEDS)
    CB = {}
    for c in conds:
        for sp in S1.SPLITS:
            for k in S2.KS:
                r = S2.chosen_readout(S[c], B, sp, k)
                CB[c, sp, k, "frozen"] = (S[c][f"{r}|{sp}|{k}|test_pred"][S2.DRAWS] == yte[sp][None]).mean(0)
                CB[c, sp, k, "ft"] = (np.stack([np.load(runs / S2.run_name(c, sp, k, d))["pred"] for d in S2.DRAWS])
                                      == yte[sp][None]).mean(0)
    cond = lambda f, t: "imagenet" if f == "imagenet" else f"{f}_s{t}"
    rows = []
    for a, b in [("plant_disease2", "imagenet"), ("plant", "imagenet"), ("plant_disease2", "plant"),
                 ("plant_disease2", "food")]:
        for m in ["frozen", "ft"]:
            gg, lo, hi, cells = Bt.gain(lambda t, sp: np.mean([CB[cond(a, t), sp, k, m] - CB[cond(b, t), sp, k, m]
                                                               for k in S2.KS], 0))
            rows.append(dict(comparison=f"{a} - {b}", mode=m, gain=100 * gg, lo=100 * lo, hi=100 * hi,
                             cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    for f in ["imagenet"] + FAMS:
        gg, lo, hi, _ = Bt.gain(lambda t, sp: np.mean([CB[cond(f, t), sp, k, "ft"] - CB[cond(f, t), sp, k, "frozen"]
                                                       for k in S2.KS], 0))
        rows.append(dict(comparison=f"{f}: fine-tuned - frozen", mode="", gain=100 * gg, lo=100 * lo, hi=100 * hi,
                         cells_pos=""))
    df = pd.DataFrame(rows)
    df.to_csv(S2.OUT / "ft_disease2.csv", index=False)
    txt = (f"DINO ViT-S / HAM10000, frozen vs fine-tuned (stage 2 recipe; k = {S2.KS}; {len(S2.DRAWS)} draws x "
           f"{len(S1.SPLITS)} splits; source seeds {SEEDS}). plant_disease2 = PlantVillage images with healthy-vs-"
           "diseased labels (points, mean over k, 95% CI):\n\n" + df.round(2).to_string(index=False))
    (S2.OUT / "ft_disease2.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "run":
        S2.run(B, T, [S2.DRAWS[a.task]], conds=CONDS)
    else:
        summarize()
