"""Three robustness checks on the screen's comparisons (stage 1, source_screen.py), run as stage 5.

(1) Classifier choice. The screen's HAM10000 few-shot evaluation (same features, splits, shots and readout selection)
    is repeated with logistic regression at C = 0.01 and C = 1 (the screen used C = 0.1), with C and the readout
    chosen jointly on validation, and with a nearest-class-mean classifier that has no hyperparameter (cosine
    similarity after standardising on the shots, as in SimpleShot).
(2) Representation drift. Linear CKA (Kornblith et al. 2019) between each source-trained network's HAM10000 features
    and the ImageNet network's, at each network stage, next to the source-training accuracy. Is the source that
    helps simply the one that changes the network least?
(3) Multiple comparisons. Bootstrap p-values for the screen's 48 source-vs-ImageNet tests (4 sources x 4 backbones x
    3 targets, best readout, mean over k), with Holm and Benjamini-Hochberg adjustment.

Steps:
  evaluate --task i     predictions of every classifier variant on HAM10000, one backbone per task (CPU; i in 0-3)
  drift                 CKA table (CPU)
  summarize             -> outputs/robustness_checks/summary.txt (CPU)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P    # noqa: E402
import second_pilot as Q   # noqa: E402
import source_screen as S1  # noqa: E402
import credibility_checks as S4  # noqa: E402
from common.bootstrap import bh, boot_p, holm  # noqa: E402
from common.heads import cosine_ncm as _cosine_ncm, fit_predict as _fit_predict  # noqa: E402

OUT = P.ROOT / "outputs" / "robustness_checks"
CLFS = ["lr0.01", "lr1", "ncm"]                       # the screen (stage 1) used lr0.1
LR_C = {"lr0.01": 0.01, "lr0.1": 0.1, "lr1": 1.0}
SUMMARY_CLFS = ["lr0.1", "lr0.01", "lr1", "lrval", "ncm"]
N_CKA = 3000                                          # HAM10000 images for CKA


def conditions(b, sources=None):
    """ImageNet and the source runs with HAM10000 features.

    Seeds 0-2, and for DINO ViT-S also the extra seeds 3-5 of the credibility checks (credibility_checks.py)."""
    runs = [f"{s}_s{t}" for s in (sources or S1.MAIN_SOURCES) for t in S1.SEEDS] + S4.extra_conditions(b)
    return ["imagenet"] + [c for c in runs if (S1.OUT / b / "ham" / f"feats_{c}.npz").exists()]


def seed_of(c):
    return int(c.rsplit("_s", 1)[1])


# ---------------------------------------------------------------- (1) classifier variants
def _eval_job(path, b, cond, r, clf, splits, y, nc, ks):
    """Runs in a worker process, so everything it needs is passed in."""
    import warnings
    warnings.filterwarnings("ignore")
    X, dims = S1.readout(np.load(path), r, b)
    res = {}
    for sp, split in splits.items():
        for k in ks:
            val_ba, test_pred = [], []
            for idx in split["shots"][k]:
                pv, pt = fit_predict(clf, X, y, idx, [split["val"], split["te"]], dims, nc)
                val_ba.append(Q.balanced_acc(pv, y[split["val"]], nc))
                test_pred.append(pt.astype(np.int8))
            res[f"{clf}|{r}|{sp}|{k}|val_ba"] = np.array(val_ba)
            res[f"{clf}|{r}|{sp}|{k}|test_pred"] = np.stack(test_pred)
    return cond, res


def evaluate(b):
    """Every classifier variant x readout for every condition. Each condition is saved as soon as it is complete."""
    from joblib import Parallel, delayed
    tab, _ = S1.load_target("ham")
    y, g, nc = tab["y"].values, tab["group"].values, 7
    splits = S1.make_splits(y, g, nc)
    d, o = S1.OUT / b / "ham", OUT / b / "ham"
    o.mkdir(parents=True, exist_ok=True)
    todo = [c for c in conditions(b) if not (o / f"preds_{c}.npz").exists()]
    jobs = [(c, r, clf) for c in todo for r in S1.readouts(b) for clf in CLFS]
    jobs.sort(key=lambda j: (j[2] != "lr1", j[1] != "cat"))           # slowest first
    need = {c: len(S1.readouts(b)) * len(CLFS) for c in todo}
    print(f"{b}: {len(todo)} conditions, {len(jobs)} jobs on {S1.cpus()} cpus", flush=True)
    t0 = time.time()
    per = {}
    for c, res in Parallel(n_jobs=S1.cpus(), verbose=2, return_as="generator_unordered")(
            delayed(_eval_job)(d / f"feats_{c}.npz", b, c, r, clf, splits, y, nc, S1.KS) for c, r, clf in jobs):
        per.setdefault(c, {}).update(res)
        need[c] -= 1
        if need[c] == 0:
            tmp = o / f"preds_{c}.tmp.npz"
            np.savez_compressed(tmp, **per.pop(c))
            os.replace(tmp, o / f"preds_{c}.npz")
            print(f"{b} {c}: done at {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- (2) representation drift
def linear_cka(A, B):
    A = A - A.mean(0)
    B = B - B.mean(0)
    return float(np.linalg.norm(A.T @ B) ** 2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B)))


def _drift_job(b, path0, path, idx):
    F0, F = np.load(path0), np.load(path)
    rs = S1.stages(b) + (["cls"] if S1.is_vit(b) else [])
    return {r: linear_cka(F0[r][idx].astype(np.float64), F[r][idx].astype(np.float64)) for r in rs}


def source_acc(b, c):
    log = json.load(open(S1.OUT / b / "ckpt" / f"{c}.json"))["log"]
    return float(log[-1]["train_acc"])


def drift():
    from joblib import Parallel, delayed
    tab, _ = S1.load_target("ham")
    idx = np.sort(np.random.RandomState(0).choice(len(tab), N_CKA, replace=False))
    jobs = [(b, c) for b in S1.BACKBONES for c in conditions(b, S1.SOURCES) if c != "imagenet"]
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_drift_job)(b, S1.OUT / b / "ham" / "feats_imagenet.npz", S1.OUT / b / "ham" / f"feats_{c}.npz", idx)
        for b, c in jobs)
    rows = [dict(backbone=b, cond=c, family=S1.family(c), seed=seed_of(c), readout=r, cka=v,
                 source_train_acc=source_acc(b, c)) for (b, c), res in zip(jobs, out) for r, v in res.items()]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "drift.csv", index=False)
    print("drift:", len(rows), "rows")


# ---------------------------------------------------------------- (3) bootstrap p-values
def stage1_tests():
    rows = []
    for t in S1.TARGETS:
        tab, _ = S1.load_target(t)
        y, g, nc = tab["y"].values, tab["group"].values, S1.n_classes(t)
        for b in S1.BACKBONES:
            d = S1.OUT / b / t
            S = {c: np.load(d / f"preds_{c}.npz") for c in S1.conditions(b, S1.MAIN_SOURCES) if not c.startswith(S1.ctrl(b))}
            te = {sp: S["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
            yte = {sp: y[te[sp]] for sp in S1.SPLITS}
            B = S4.BootS(yte, {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}, nc, S1.SEEDS)

            def cb(c, sp, k):
                r = max(S1.readouts(b), key=lambda r: S[c][f"{r}|{sp}|{k}|val_ba"].mean())
                return (S[c][f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]).mean(0)
            base = {(sp, k): cb("imagenet", sp, k) for sp in S1.SPLITS for k in S1.KS}
            for s in S1.MAIN_SOURCES:
                gg, bs = boot_dist(B, S1.SEEDS, lambda t_, sp: np.mean(
                    [cb(f"{s}_s{t_}", sp, k) - base[sp, k] for k in S1.KS], 0))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                rows.append(dict(target=t, backbone=b, source=s, gain=100 * gg, lo=100 * lo, hi=100 * hi, p=boot_p(bs)))
            print(f"tests: {t} {b}", flush=True)
    df = pd.DataFrame(rows)
    df["p_holm"], df["q_bh"] = holm(df.p), bh(df.p)
    return df


# ---------------------------------------------------------------- summary
def robustness():
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    rows, accs = [], []
    for b in S1.BACKBONES:
        o = OUT / b / "ham"
        conds = [c for c in conditions(b) if (o / f"preds_{c}.npz").exists()
                 and (S1.OUT / b / "ham" / f"preds_{c}.npz").exists()]
        if "imagenet" not in conds:
            continue
        P1 = {c: np.load(S1.OUT / b / "ham" / f"preds_{c}.npz") for c in conds}
        P5 = {c: np.load(o / f"preds_{c}.npz") for c in conds}
        te = {sp: P1["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
        yte = {sp: y[te[sp]] for sp in S1.SPLITS}
        gidx = {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}
        seeds = {f: sorted(seed_of(c) for c in conds if S1.family(c) == f) for f in S1.MAIN_SOURCES}
        boots = {}

        def boot(sd):
            if tuple(sd) not in boots:
                boots[tuple(sd)] = S4.BootS(yte, gidx, 7, sd)
            return boots[tuple(sd)]

        def arr(c, clf, r, sp, k, what):
            return P1[c][f"{r}|{sp}|{k}|{what}"] if clf == "lr0.1" else P5[c][f"{clf}|{r}|{sp}|{k}|{what}"]

        for clf in SUMMARY_CLFS:
            cands = [(cl, r) for cl in (["lr0.01", "lr0.1", "lr1"] if clf == "lrval" else [clf]) for r in S1.readouts(b)]
            memo = {}

            def cb(c, sp, k):
                if (c, sp, k) not in memo:
                    cl, r = max(cands, key=lambda x: arr(c, x[0], x[1], sp, k, "val_ba").mean())
                    memo[c, sp, k] = (arr(c, cl, r, sp, k, "test_pred") == yte[sp][None]).mean(0)
                return memo[c, sp, k]

            for f in ["imagenet"] + S1.MAIN_SOURCES:
                cs = ["imagenet"] if f == "imagenet" else [f"{f}_s{t}" for t in seeds[f]]
                if cs:
                    accs.append(dict(backbone=b, classifier=clf, family=f, ba=100 * np.mean(
                        [boot(S1.SEEDS).ba(cb(c, sp, k), sp) for c in cs for sp in S1.SPLITS for k in S1.KS])))
            comps = [(s, "imagenet") for s in S1.MAIN_SOURCES] + [("plant", "food")]
            for a, c0 in comps:
                sd = seeds[a] if c0 == "imagenet" else sorted(set(seeds[a]) & set(seeds[c0]))
                if len(sd) < 2:
                    continue
                gg, lo, hi, cells = boot(sd).gain(lambda t_, sp: np.mean(
                    [cb(f"{a}_s{t_}", sp, k) - cb("imagenet" if c0 == "imagenet" else f"{c0}_s{t_}", sp, k)
                     for k in S1.KS], 0))
                rows.append(dict(backbone=b, classifier=clf, comparison=f"{a} - {c0}", gain=100 * gg, lo=100 * lo,
                                 hi=100 * hi, cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}", seeds=len(sd)))
            print(f"robustness: {b} {clf}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(accs)


def summarize():
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["Leaves to Lesions -- stage 5: robustness of the stage 1 comparisons.", ""]
    rob, acc = robustness()
    if not rob.empty:
        rob.to_csv(OUT / "classifiers.csv", index=False)
        acc.to_csv(OUT / "classifiers_accuracy.csv", index=False)
        L.append("(1) HAM10000 few-shot gains under other classifiers (points, mean over k = 5/20/50; 95% CI over seeds x "
                 "splits x lesions). lr0.1 = stage 1; lrval = C in {0.01, 0.1, 1} and readout chosen on validation; "
                 "ncm = nearest class mean (cosine, standardised on the shots).\n")
        txt = rob.assign(txt=[f"{r.gain:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] {r.cells_pos}" for r in rob.itertuples()])
        for b, grp in txt.groupby("backbone", sort=False):
            L.append(f"{b} ({', '.join(f'{c}: {n} seeds' for c, n in grp.groupby('comparison', sort=False).seeds.first().items())})")
            L.append(grp.pivot_table(index="classifier", columns="comparison", values="txt", aggfunc="first")
                     .reindex(SUMMARY_CLFS).to_string() + "\n")
        L.append("Balanced accuracy (%), mean over seeds, splits and k:\n")
        L.append(acc.pivot_table(index=["backbone", "classifier"], columns="family", values="ba")
                 .reindex(columns=["imagenet"] + S1.MAIN_SOURCES).round(1).to_string())
    if (OUT / "drift.csv").exists():
        dr = pd.read_csv(OUT / "drift.csv")
        L.append("\n(2) Representation drift: linear CKA with the ImageNet network's HAM10000 features (1 = unchanged), "
                 f"{N_CKA} images, mean over seeds; last column = final source-training accuracy.\n")
        t = dr.pivot_table(index=["backbone", "family"], columns="readout", values="cka")
        t = t[[r for r in ["s2", "s3", "s4", "b6", "b9", "b12", "cls"] if r in t.columns]]
        t["source_train_acc"] = dr.groupby(["backbone", "family"]).source_train_acc.mean()
        L.append(t.round(3).to_string())
    tests = stage1_tests()
    tests.to_csv(OUT / "stage1_tests.csv", index=False)
    L.append("\n(3) The 48 source-vs-ImageNet tests of stage 1 (best readout, mean over k; bootstrap p-values, two-sided), "
             "with Holm (family-wise) and Benjamini-Hochberg (false discovery rate) adjustment over all 48:\n")
    L.append(tests.round({"gain": 2, "lo": 2, "hi": 2, "p": 4, "p_holm": 4, "q_bh": 4}).to_string(index=False))
    L.append(f"\nSignificant after Holm (0.05): {int((tests.p_holm < 0.05).sum())}; after BH (q < 0.05): "
             f"{int((tests.q_bh < 0.05).sum())}; unadjusted p < 0.05: {int((tests.p < 0.05).sum())}.")
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
def fit_predict(clf, X, y, idx, evals, dims, nc):
    """second_pilot.fit_predict with logistic regression at another C, or nearest class mean on L2-normalized
    standardized features."""
    if clf in LR_C:
        return _fit_predict(X, y, idx, evals, dims, LR_C[clf])
    return _cosine_ncm(X, y, idx, evals, dims, nc)


def boot_dist(B, seeds, diff):
    """The screen's hierarchical bootstrap (S1.Boot.gain), returning the bootstrap distribution of the mean gain."""
    assert list(seeds) == B.seeds, (seeds, B.seeds)
    g, bs, _ = B.dist(diff)
    return g, bs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["evaluate", "drift", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "evaluate":
        evaluate(S1.BACKBONES[a.task])
    elif a.step == "drift":
        drift()
    else:
        summarize()
