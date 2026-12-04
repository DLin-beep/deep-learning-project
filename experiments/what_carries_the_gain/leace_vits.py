"""Runs the DINO ViT-S part of credibility_checks.leace(), the LEACE test of the credibility checks (stage 4), on its own.

It leaves out the ResNet-50 features that the full leace() also erases, so the ViT-S results do not wait for them."""
import sys
from pathlib import Path
for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import numpy as np
from joblib import Parallel, delayed
import source_screen as S1, credibility_checks as S4

if __name__ == "__main__":
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    b, r = S4.EXTRA_BACKBONE, "cls"
    conds = [c for c in S4.base_conditions(b) if S1.family(c) in ("imagenet", "plant", "food")]
    Z = S4.load_isic("isic_attr")[0][S4.ATTRS].values.astype(float)
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(S4._leace_job)(S4.OUT / b / "isic_attr" / f"feats_{c}.npz", S1.OUT / b / "ham" / f"feats_{c}.npz", Z, b, r,
                               splits, y, S1.KS, S4.N_RANDOM) for c in conds)
    (S4.OUT / b / "leace").mkdir(parents=True, exist_ok=True)
    for c, res in zip(conds, out):
        np.savez_compressed(S4.OUT / b / "leace" / f"{c}.npz", readout=r, **res)
    print("saved", conds)
