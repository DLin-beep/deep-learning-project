"""The source and label controls of e3_object_control.py, scored on the screen's other two targets (ChestX-ray14, DDR).

The network is DINO ViT-S with 6 seeds, paired by seed. Splits, shots and readout selection are the screen's.

Usage, from the project root (writes pilot/out_s4/controls_cxr_ddr.txt):
  python -I archive/paper-v1/3_what_carries_the_gain/e3_controls_other_targets.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_screen as S1  # noqa: E402
import e2_credibility as S4  # noqa: E402

B, SEEDS = "vits_dino", S1.SEEDS + S4.EXTRA_SEEDS
FAMS = ["plant", "food", "coil", "plant_species", "plant_disease2"]
COMPS = [("plant", "imagenet"), ("food", "imagenet"), ("plant", "food"), ("plant_species", "imagenet"),
         ("plant_disease2", "imagenet"), ("coil", "imagenet"), ("plant_species", "plant"), ("plant_disease2", "plant")]

if __name__ == "__main__":
    rows = []
    for t in ["cxr", "ddr"]:
        tab, _ = S1.load_target(t)
        y, g, nc = tab["y"].values, tab["group"].values, S1.n_classes(t)
        d = S1.OUT / B / t
        P = {c: np.load(d / f"preds_{c}.npz") for c in ["imagenet"] + [f"{f}_s{s}" for f in FAMS for s in SEEDS]}
        te = {sp: P["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
        yte = {sp: y[te[sp]] for sp in S1.SPLITS}
        Bt = S4.BootS(yte, {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}, nc, SEEDS)

        def cb(c, sp):
            return np.mean([(P[c][f"{max(S1.readouts(B), key=lambda r: P[c][f'{r}|{sp}|{k}|val_ba'].mean())}|{sp}|{k}|test_pred"]
                             == yte[sp][None]).mean(0) for k in S1.KS], 0)

        cond = lambda f, s: "imagenet" if f == "imagenet" else f"{f}_s{s}"
        for a, b in COMPS:
            gg, lo, hi, cells = Bt.gain(lambda s, sp: cb(cond(a, s), sp) - cb(cond(b, s), sp))
            rows.append(dict(target=t, comparison=f"{a} - {b}", gain=100 * gg, lo=100 * lo, hi=100 * hi,
                             cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
        print("done", t, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(S4.OUT / "controls_cxr_ddr.csv", index=False)
    df = df.assign(txt=[f"{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] {r.cells_pos}" for r in df.itertuples()])
    txt = (f"Source and label controls on ChestX-ray14 and DDR, DINO ViT-S, seeds {SEEDS} (points, mean over k = "
           "5/20/50, 95% CI, cells positive):\n\n"
           + df.pivot(index="comparison", columns="target", values="txt").reindex([f"{a} - {b}" for a, b in COMPS]).to_string())
    (S4.OUT / "controls_cxr_ddr.txt").write_text(txt)
    print(txt)
