"""Scores the object-centric and label controls (object_control.py) on DINO ViT-S, 6 seeds, paired by seed.

HAM10000 uses the screen's splits, with the readout chosen on validation. The ISIC 2018 test set uses the external
classifiers of the credibility checks (credibility_checks.py)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import source_screen as S1  # noqa: E402
import credibility_checks as S4  # noqa: E402

B = os.environ.get("ADHOC_BACKBONE", "vits_dino")
SEEDS = S1.SEEDS + (S4.EXTRA_SEEDS if B == S4.EXTRA_BACKBONE else [])
SEEDS = [int(t) for t in os.environ["ADHOC_SEEDS"].split(",")] if "ADHOC_SEEDS" in os.environ else SEEDS
TAG = ("" if B == "vits_dino" else f"_{B}") + (f"_{len(SEEDS)}seeds" if "ADHOC_SEEDS" in os.environ else "")
FAMS = ["plant", "food", "coil", "plant_species", "plant_disease2"]
COMPS = [("coil", "imagenet"), ("coil", "food"), ("coil", "plant"), ("plant_species", "imagenet"),
         ("plant_species", "plant"), ("plant_species", "coil"), ("plant_disease2", "imagenet"),
         ("plant_disease2", "plant"), ("plant_disease2", "plant_species"), ("plant", "imagenet"), ("food", "imagenet"),
         ("plant", "food")]

if __name__ == "__main__":
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    d = S1.OUT / B / "ham"
    P = {c: np.load(d / f"preds_{c}.npz") for c in ["imagenet"] + [f"{f}_s{t}" for f in FAMS for t in SEEDS]}
    te = {sp: P["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
    yte = {sp: y[te[sp]] for sp in S1.SPLITS}
    Bh = S4.BootS(yte, {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}, 7, SEEDS)

    def ham(c, sp):
        return np.mean([(P[c][f"{max(S1.readouts(B), key=lambda r: P[c][f'{r}|{sp}|{k}|val_ba'].mean())}|{sp}|{k}|test_pred"]
                         == yte[sp][None]).mean(0) for k in S1.KS], 0)

    ti, _ = S4.load_isic("isic_test")
    ye = ti["y"].values
    E = {c: np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz") for c in P}
    Be = S4._boot_ext(len(ye), ye, SEEDS)

    def isic(c, sp):
        return np.mean([(E[c][f"best|{sp}|{k}"] == ye[None]).mean(0) for k in S1.KS], 0)

    cond = lambda f, t: "imagenet" if f == "imagenet" else f"{f}_s{t}"
    rows = []
    for a, b in COMPS:
        for name, Bx, cb in [("HAM10000", Bh, ham), ("ISIC 2018 test", Be, isic)]:
            gg, lo, hi, cells = Bx.gain(lambda t, sp: cb(cond(a, t), sp) - cb(cond(b, t), sp))
            rows.append(dict(comparison=f"{a} - {b}", test=name, gain=100 * gg, lo=100 * lo, hi=100 * hi,
                             cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    df = pd.DataFrame(rows)
    df.to_csv(S4.OUT / f"object_control{TAG}.csv", index=False)
    df = df.assign(txt=[f"{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] {r.cells_pos}" for r in df.itertuples()])
    txt = (f"Object-centric and label controls, {B}, seeds {SEEDS} (points, mean over k = 5/20/50, 95% CI, cells positive). coil = "
           "COIL-100, isolated everyday objects on black (no plants); plant_species / plant_disease2 = PlantVillage images "
           "with species labels only (14 classes) / healthy-vs-diseased labels only (2 classes):\n\n"
           + df.pivot(index="comparison", columns="test", values="txt").reindex([f"{a} - {b}" for a, b in COMPS]).to_string())
    (S4.OUT / f"object_control{TAG}.txt").write_text(txt)
    print(txt)
