"""Zero-label anomaly detection, testing whether the sources teach "something is wrong" without target labels.

The tests and decision rules were fixed before any run. Each image is represented by its
frozen DINO ViT-S CLS features. Its anomaly score is its mean cosine distance to its 5 nearest normal reference images.
The measure is AUROC, with a paired bootstrap over test images (within normal and abnormal) and training seeds. The
features are the ones made by e6_task_by_domain.py and e5_synthetic_defects.py.
Step (SLURM job in longleaf/6_other_targets/zero_label/):
  summarize   -> pilot/out_s35/summary.txt (CPU)
"""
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

OUT = P.ROOT / "pilot" / "out_s35"
SEEDS = S22.SEEDS
B, K, N_BOOT = "vits_dino", 5, 2000
FAMILIES = ["imagenet", "plant_disease2", "plant_species", "food", "visa_defect", "visa_object", "coil_blotch", "coil",
            "synth_food", "synth_noise", "synth_skin"]
NAMES = {"imagenet": "ImageNet only", "plant_disease2": "Plants, healthy vs diseased", "plant_species": "Plants, species",
         "food": "Food-101", "visa_defect": "VisA, defective vs normal", "visa_object": "VisA, object type",
         "coil_blotch": "COIL-100, blotched vs clean", "coil": "COIL-100, identity",
         "synth_food": "Synthetic defects, Food-101 photos", "synth_noise": "Synthetic defects, procedural images",
         "synth_skin": "Synthetic defects, unlabeled skin"}
COMPS = [("plant_disease2", "imagenet"), ("plant_disease2", "plant_species"), ("visa_defect", "visa_object"),   # Z1-Z3
         ("visa_defect", "imagenet"), ("coil_blotch", "coil"), ("food", "imagenet"), ("synth_food", "food"),
         ("synth_noise", "imagenet"), ("synth_skin", "imagenet")]
NV = P.HAM_CLASSES.index("NV")
MEL = P.HAM_CLASSES.index("MEL")


def conds(f):
    return [f] if f == "imagenet" else [f"{f}_s{t}" for t in SEEDS]


def unit_cls(path):
    X = S1.readout(np.load(path), "cls", B)[0]
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def knn_score(ref, test):
    sims = np.concatenate([test[i:i + 512] @ ref.T for i in range(0, len(test), 512)])
    return 1.0 - np.sort(sims, axis=1)[:, -K:].mean(1)


def auroc(score, y):
    """Rank-based AUROC of score for y = 1 (abnormal) vs 0; ties get average ranks."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def skin_scores():
    """ISIC 2018 test images scored against every HAM10000 nevus."""
    ham, _ = S1.load_target("ham")
    ye = S4.load_isic("isic_test")[0]["y"].values
    ref_rows = np.flatnonzero(ham["y"].values == NV)
    sc = {}
    for f in FAMILIES:
        for c in conds(f):
            ref = unit_cls(S1.OUT / B / "ham" / f"feats_{c}.npz")[ref_rows]
            sc[c] = knn_score(ref, unit_cls(S4.target_dir(B, "isic_test") / f"feats_{c}.npz"))
    return sc, ye


def mvtec_scores():
    tab = pd.read_csv(S4.OUT / "cache" / "mvtec_ad_index.csv")
    sc = {}
    for f in FAMILIES:
        for c in conds(f):
            X = unit_cls(S4.target_dir(B, "mvtec_ad") / f"feats_{c}.npz")
            s = np.full(len(tab), np.nan)
            for cat in tab.category.unique():
                tr = np.flatnonzero((tab.category == cat) & (tab.split == "train"))
                te = np.flatnonzero((tab.category == cat) & (tab.split == "test"))
                s[te] = knn_score(X[tr], X[te])
            sc[c] = s
    return sc, tab


def boot(stat, groups, rng):
    """Paired bootstrap: resample seeds, and test images within each (group, label) stratum."""
    out = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        seeds = rng.choice(SEEDS, len(SEEDS))
        out.append(stat(idx, seeds))
    return np.array(out)


def summarize():
    rng = np.random.RandomState(0)
    rows, levels = [], []
    sk, ye = skin_scores()
    mv, tab = mvtec_scores()
    test = tab.split.values == "test"
    cats = sorted(tab.category.unique())
    settings = {
        "ISIC: nevus vs other lesions": (sk, (ye != NV).astype(int), np.arange(len(ye)), [np.zeros(len(ye), int)]),
        "ISIC: melanoma vs nevus": (sk, (ye == MEL).astype(int), np.flatnonzero((ye == NV) | (ye == MEL)), None),
        "MVTec AD (mean over categories)": (mv, tab.y.values, np.flatnonzero(test), None)}
    for name, (sc, y, rows_used, _) in settings.items():
        if name.startswith("MVTec"):
            cat_of = tab.category.values
            strata = [np.flatnonzero(test & (cat_of == c) & (tab.y.values == v)) for c in cats for v in (0, 1)]

            def fam_auc(f, idx, seeds, sc=sc, y=y, cat_of=cat_of):
                cs = conds(f) if f == "imagenet" else [f"{f}_s{t}" for t in seeds]
                return np.mean([np.mean([auroc(sc[c][idx[cat_of[idx] == k]], y[idx[cat_of[idx] == k]])
                                         for k in cats]) for c in cs])
        else:
            strata = [rows_used[y[rows_used] == v] for v in (0, 1)]

            def fam_auc(f, idx, seeds, sc=sc, y=y):
                cs = conds(f) if f == "imagenet" else [f"{f}_s{t}" for t in seeds]
                return np.mean([auroc(sc[c][idx], y[idx]) for c in cs])
        full = np.concatenate(strata)
        for f in FAMILIES:
            levels.append(dict(setting=name, network=NAMES[f], auroc=fam_auc(f, full, SEEDS)))
        for a, b in COMPS:
            d = boot(lambda idx, seeds: fam_auc(a, idx, seeds) - fam_auc(b, idx, seeds), strata, rng)
            rows.append(dict(setting=name, comparison=f"{NAMES[a]} - {NAMES[b]}",
                             diff=fam_auc(a, full, SEEDS) - fam_auc(b, full, SEEDS),
                             lo=float(np.quantile(d, 0.025)), hi=float(np.quantile(d, 0.975))))
    gains, levels = pd.DataFrame(rows), pd.DataFrame(levels)
    get = lambda s, a, b: gains[(gains.setting == s) & (gains.comparison == f"{NAMES[a]} - {NAMES[b]}")].iloc[0]
    z = [bool(get("ISIC: nevus vs other lesions", *COMPS[0]).lo > 0),
         bool(get("ISIC: nevus vs other lesions", *COMPS[1]).lo > 0),
         bool(get("MVTec AD (mean over categories)", *COMPS[2]).lo > 0)]
    rules = pd.DataFrame([dict(rule="Z1", test="ISIC: healthy vs diseased beats ImageNet only", holds=z[0]),
                          dict(rule="Z2", test="ISIC: healthy vs diseased beats species-only labels", holds=z[1]),
                          dict(rule="Z3", test="MVTec AD: VisA defective vs normal beats VisA object type", holds=z[2])])
    reading = ("The plant task teaches 'something is wrong' in a form usable with zero target labels." if z[0] and z[1]
               else "Abnormality training helps zero-label detection in its own domain only." if z[2] else
               "The effect needs target labels: a few-shot effect, not a general sense of abnormality.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    gains["txt"] = [f"{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for r in gains.itertuples()]
    L = ["Leaves to Lesions -- zero-label anomaly detection (DINO ViT-S CLS, 5 nearest normal images; tests fixed in "
         "pilot/6_other_targets/plan_zero_label.md before any run).", "", "AUROC:\n",
         levels.pivot(index="network", columns="setting", values="auroc").reindex(list(NAMES.values())).round(3)
         .to_string(), "", "Paired differences in AUROC (95% bootstrap CI over test images and seeds):\n",
         gains.pivot(index="comparison", columns="setting", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS]).to_string(), "",
         "Pre-registered predictions:\n", rules.set_index("rule").to_string(), "", "Reading: " + reading]
    (OUT / "summary.txt").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    summarize()
