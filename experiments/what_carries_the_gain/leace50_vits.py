"""Follow-up to the LEACE test of the credibility checks (stage 4, credibility_checks.py) for DINO ViT-S.

It runs 50 random erasures, the first 10 of which are the credibility checks' own, and gives a paired
hierarchical-bootstrap CI for the drop in the PlantVillage gain when the attribute directions are erased."""
import sys
from pathlib import Path
for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import source_screen as S1, credibility_checks as S4

N_RANDOM = 50
if __name__ == "__main__":
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    b, r = S4.EXTRA_BACKBONE, "cls"
    d = S4.OUT / b / "leace50"
    d.mkdir(parents=True, exist_ok=True)
    conds = [c for c in S4.base_conditions(b) if S1.family(c) in ("imagenet", "plant", "food")]
    todo = [c for c in conds if not (d / f"{c}.npz").exists()]
    Z = S4.load_isic("isic_attr")[0][S4.ATTRS].values.astype(float)
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(S4._leace_job)(S4.OUT / b / "isic_attr" / f"feats_{c}.npz", S1.OUT / b / "ham" / f"feats_{c}.npz", Z, b, r,
                               splits, y, S1.KS, N_RANDOM) for c in todo)
    for c, res in zip(todo, out):
        np.savez_compressed(d / f"{c}.npz", readout=r, **res)
    Lz = {c: np.load(d / f"{c}.npz") for c in conds}
    te = {sp: splits[sp]["te"] for sp in S1.SPLITS}
    yte = {sp: y[te[sp]] for sp in S1.SPLITS}
    gidx = {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}
    erasers = ["none", "attributes"] + [f"random{i}" for i in range(N_RANDOM)]
    rows = []
    for fam in ["plant", "food"]:
        seeds = sorted(int(c.rsplit("_s", 1)[1]) for c in conds if S1.family(c) == fam)
        B = S4.BootS(yte, gidx, 7, seeds)
        cb = lambda c, e, sp: np.mean([(Lz[c][f"{e}|{sp}|{k}"] == yte[sp][None]).mean(0) for k in S1.KS], 0)
        gain = lambda e: B.gain(lambda t, sp: cb(f"{fam}_s{t}", e, sp) - cb("imagenet", e, sp))
        drop = lambda e: B.gain(lambda t, sp: (cb(f"{fam}_s{t}", "none", sp) - cb("imagenet", "none", sp))
                                - (cb(f"{fam}_s{t}", e, sp) - cb("imagenet", e, sp)))
        g0, ga = gain("none"), gain("attributes")
        da = drop("attributes")
        rd = np.array([drop(f"random{i}")[0] for i in range(N_RANDOM)])
        rows.append(dict(source=fam, seeds=len(seeds), gain_none=100 * g0[0], gain_none_ci=f"[{100 * g0[1]:+.2f}, {100 * g0[2]:+.2f}]",
                         gain_attr=100 * ga[0], gain_attr_ci=f"[{100 * ga[1]:+.2f}, {100 * ga[2]:+.2f}]",
                         drop_attr=100 * da[0], drop_attr_ci=f"[{100 * da[1]:+.2f}, {100 * da[2]:+.2f}]",
                         drop_random_mean=100 * rd.mean(), drop_random_p95=100 * np.percentile(rd, 95),
                         drop_random_max=100 * rd.max(), p_random=(1 + (rd >= da[0]).sum()) / (1 + N_RANDOM)))
    df = pd.DataFrame(rows)
    df.to_csv(S4.OUT / "leace50_vits_dino.csv", index=False)
    txt = ("DINO ViT-S (CLS readout): few-shot HAM10000 gain over ImageNet before / after erasing the 5 ISIC 2018 attribute "
           f"directions (LEACE fitted on ISIC Task 2 features), and the drop vs {N_RANDOM} random rank-5 erasures "
           "(points, mean over k; CIs: hierarchical bootstrap over seeds, splits and test lesions; p_random = share of "
           "random erasures dropping at least as much, with +1 correction):\n\n" + df.round(3).to_string(index=False))
    (S4.OUT / "leace50_vits_dino.txt").write_text(txt)
    print(txt)
