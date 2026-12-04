"""Does the source-size effect (stage 13, source_size.py) come from how far training moved each network's
features away from ImageNet's? The tests were fixed before any distance was
computed.
  distance   1 - linear CKA with ImageNet-only DINO ViT-S features on the 10,015 HAM10000 images. Primary layer: the
             CLS token after the final norm (the readout the few-shot classifier chose in 957 of 990 cases). Blocks 9
             and 12 (mean of patch tokens) are secondary. Block 6 is frozen, so it is identical to ImageNet's.
  gain       balanced-accuracy points over ImageNet-only on the held-out ISIC 2018 test set (and HAM10000), at the
             validation-chosen readout, averaged over splits, k and draws. One number per network, as in the other
             experiments.
  intervals  bootstrap over the 6 training seeds. A resample keeps every variant of each drawn seed.
Usage (from the project root):
  python -I experiments/good_sources/size_vs_distance.py  ->  outputs/source_size/dose.txt"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import almost_surely as A  # noqa: E402
import source_screen as S1        # noqa: E402
import credibility_checks as S4        # noqa: E402
import source_size as S13      # noqa: E402

B = "vits_dino"
SEEDS = S13.SEEDS
LAYERS = ["cls", "b12", "b9"]
N_BOOT = 5000
VARIANTS = S13.ARM_E + [s for s in S13.ARM_S if s not in S13.ARM_E]
ABNORMAL = ["plant_disease2", "plant_div2", "plant_div5", "plant_div8", "pool_abnormal", "visa_defect",
            "fruit_quality", "fruit_quality_crop", "histo_cancer"]     # binary abnormal-vs-normal labels
SPECIES_DISEASE = ["plant", "plant_blur", "plant_gray", "plant_shuf", "plant_grid", "plant_gridshuf"]


def cka(X, Y):
    """Linear CKA (Kornblith et al., 2019) between two feature matrices of the same images."""
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))


def measures():
    """One row per network: distance from ImageNet at each layer, and the gain over ImageNet-only on ISIC and HAM."""
    tab, _ = S1.load_target("ham")
    y = tab["y"].values
    splits = S1.make_splits(y, tab["group"].values, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    ham_dir, isic_dir = S1.OUT / B / "ham", S4.OUT / B / "isic_test"

    def ba(c):
        Pr, E = np.load(ham_dir / f"preds_{c}.npz"), np.load(isic_dir / f"ext_{c}.npz")
        return (np.mean([A.ba(E[f"best|{sp}|{k}"] == ye[None], ye).mean() for sp in S1.SPLITS for k in S1.KS]),
                np.mean([A.ba(A.ham_correct(Pr, sp, k, yte[sp]), yte[sp]).mean() for sp in S1.SPLITS for k in S1.KS]))

    ref = np.load(ham_dir / "feats_imagenet.npz")
    ref = {l: ref[l].astype(np.float64) for l in LAYERS}
    base = ba("imagenet")
    conds = sorted(p.name[len("ext_"):-len(".npz")] for p in isic_dir.glob("ext_*_s[0-9].npz")
                   if (ham_dir / f"feats_{p.name[4:]}").exists() and (ham_dir / f"preds_{p.name[4:]}").exists())
    rows = []
    for c in conds:
        F = np.load(ham_dir / f"feats_{c}.npz")
        isic, ham = ba(c)
        rows.append(dict(cond=c, source=S1.family(c), seed=int(c.rsplit("_s", 1)[1]),
                         **{f"dist_{l}": 1 - cka(F[l].astype(np.float64), ref[l]) for l in LAYERS},
                         isic_gain=100 * (isic - base[0]), ham_gain=100 * (ham - base[1])))
    return pd.DataFrame(rows)


def boot(d, stat, seed=0):
    """stat on the networks, and its 95% interval over N_BOOT seed resamples."""
    rng = np.random.RandomState(seed)
    by_seed = {t: d[d.seed == t] for t in SEEDS}
    draws = [stat(pd.concat([by_seed[t] for t in rng.choice(SEEDS, len(SEEDS))])) for _ in range(N_BOOT)]
    return stat(d), *np.nanpercentile(draws, [2.5, 97.5])   # nan: a resample of one seed has nothing within variants


def slope(col, arm):
    def f(d):
        a = d[d.source.isin(arm)]
        return np.polyfit(np.log2(a.source.map(S1.size_n).values), a[col].values, 1)[0]
    return f


def rho_variants(col, gain="isic_gain"):
    def f(d):
        m = d.groupby("source")[[col, gain]].mean()
        return spearmanr(m[col], m[gain])[0]
    return f


def fit(col, which):
    """Least-squares fit of ISIC gain ~ distance + log2(size) over the networks. which = 0 returns the distance term
    (points per 0.1 of distance), which = 1 the size term (points per doubling)."""
    def f(d):
        X = np.column_stack([np.ones(len(d)), d[col].values / 0.1, np.log2(d.source.map(S1.size_n).values)])
        return np.linalg.lstsq(X, d.isic_gain.values, rcond=None)[0][1 + which]
    return f


def within(col, gain="isic_gain"):
    def f(d):
        c = d.groupby("source")[[col, gain]].transform(lambda s: s - s.mean())
        return spearmanr(c[col], c[gain])[0]
    return f


def main():
    out = S13.OUT
    out.mkdir(parents=True, exist_ok=True)
    M = measures()
    M.to_csv(out / "dose_networks.csv", index=False)
    S = M[M.source.isin(VARIANTS)]
    assert len(S) == len(VARIANTS) * len(SEEDS), len(S)
    txt = lambda v, lo, hi, f="+.3f": f"{v:{f}} [{lo:{f}}, {hi:{f}}]"

    tests = []
    for l in LAYERS:
        col = f"dist_{l}"
        tests += [dict(layer=l, test="D1 slope of distance per doubling, arm E (10 epochs)",
                       value=boot(S, slope(col, S13.ARM_E))),
                  dict(layer=l, test="D1 slope of distance per doubling, arm S (840 steps)",
                       value=boot(S, slope(col, S13.ARM_S))),
                  dict(layer=l, test="D2 Spearman, distance vs ISIC gain, 11 variant means",
                       value=boot(S, rho_variants(col))),
                  dict(layer=l, test="D3 gain per 0.1 of distance, given size", value=boot(S, fit(col, 0))),
                  dict(layer=l, test="D3 gain per doubling of size, given distance", value=boot(S, fit(col, 1))),
                  dict(layer=l, test="Spearman, distance vs HAM10000 gain, 11 variant means",
                       value=boot(S, rho_variants(col, "ham_gain"))),
                  dict(layer=l, test="Within variants: Spearman across seeds, centred, pooled",
                       value=boot(S, within(col)))]
    T = pd.DataFrame([dict(layer=t["layer"], test=t["test"], estimate=t["value"][0], lo=t["value"][1],
                           hi=t["value"][2]) for t in tests])
    T.to_csv(out / "dose_tests.csv", index=False)
    get = lambda test, l="cls": T[(T.layer == l) & (T.test.str.startswith(test))].iloc[0]
    d1 = get("D1 slope of distance per doubling, arm E").lo > 0 and get("D1 slope of distance per doubling, arm S").lo > 0
    d2 = get("D2").hi < 0
    d3 = get("D3 gain per 0.1").hi < 0 and get("D3 gain per doubling").lo <= 0 <= get("D3 gain per doubling").hi
    verdict = pd.DataFrame([dict(rule="D1", test="more data moves the features further (both arms)", holds=bool(d1)),
                            dict(rule="D2", test="further means less gain (variant means)", holds=bool(d2)),
                            dict(rule="D3", test="distance accounts for the size effect", holds=bool(d3))])
    verdict.to_csv(out / "dose_verdict.csv", index=False)
    if not d1:
        reading = ("More data does not move the features further: the decline comes from what the network learns, "
                   "not how far it moves.")
    elif not d2:
        reading = ("More data moves the features further, but distance does not track the gain: the decline is not a "
                   "dose effect of this kind.")
    elif not d3:
        reading = ("More data moves the features further, and further goes with less gain, but distance does not "
                   "account for the whole size effect.")
    else:
        reading = ("A dose effect: more data moves the features further from ImageNet, and the distance, not the "
                   "data as such, costs transfer.")

    V = S.groupby("source")[[f"dist_{l}" for l in LAYERS] + ["isic_gain", "ham_gain"]].mean().reindex(VARIANTS)
    V.insert(0, "steps", [S13.steps(s) for s in V.index])
    V.insert(0, "images", [S1.size_n(s) for s in V.index])
    others = M[~M.source.isin(VARIANTS)]
    O = others.groupby("source").agg(seeds=("seed", "nunique"), dist_cls=("dist_cls", "mean"),
                                     isic_gain=("isic_gain", "mean"), ham_gain=("ham_gain", "mean"))
    O.insert(0, "labels", ["abnormal vs normal" if s in ABNORMAL else "species x disease" if s in SPECIES_DISEASE
                           else "identity" for s in O.index])
    O = O.sort_values("dist_cls")
    six = O[O.seeds == len(SEEDS)].index
    rho_all = boot(others[others.source.isin(six)], rho_variants("dist_cls"))
    rho_ab = boot(others[others.source.isin([s for s in six if s in ABNORMAL])], rho_variants("dist_cls"))
    ab = O[O.labels == "abnormal vs normal"]
    rest = O[O.labels != "abnormal vs normal"]

    L = ["Leaves to Lesions -- dose check on stage 13's networks (DINO ViT-S; distance = 1 - linear CKA with "
         "ImageNet-only features on 10,015 HAM10000 images; tests fixed in a written plan before any distance was "
         "computed).", "",
         "Stage 13 variants, means over 6 seeds (gains in balanced-accuracy points over ImageNet-only):\n",
         V.round({"dist_cls": 4, "dist_b12": 4, "dist_b9": 4, "isic_gain": 2, "ham_gain": 2}).to_string(), "",
         "Tests (estimate [95% bootstrap interval over seeds]):\n"]
    for l in LAYERS:
        L += [f"layer {l}" + (" (primary)" if l == "cls" else "") + ":"]
        L += [f"  {r.test}: {txt(r.estimate, r.lo, r.hi)}" for r in T[T.layer == l].itertuples()]
    L += ["", "Pre-registered verdict (primary layer, ISIC 2018 test):\n", verdict.to_string(index=False), "",
          "Reading: " + reading, "",
          "Reported, not deciding -- where the other DINO ViT-S sources sit (CLS distance, gains):\n",
          O.round({"dist_cls": 4, "isic_gain": 2, "ham_gain": 2}).to_string(), "",
          f"Spearman, CLS distance vs ISIC gain across the {len(six)} other sources with 6 seeds: "
          f"{txt(*rho_all)}; across the abnormal-vs-normal sources only: {txt(*rho_ab)}.",
          f"Mean CLS distance, abnormal-vs-normal sources {ab.dist_cls.mean():.4f} (ISIC gain {ab.isic_gain.mean():+.2f}"
          f"); other sources {rest.dist_cls.mean():.4f} (ISIC gain {rest.isic_gain.mean():+.2f})."]
    text = "\n".join(L)
    (out / "dose.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
