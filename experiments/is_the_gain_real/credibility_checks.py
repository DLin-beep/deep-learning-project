"""Credibility checks on the screen's findings (stage 1, source_screen.py), run as stage 4.

(1) Held-out test set. Few-shot classifiers are trained exactly as in the screen (HAM10000 shots and splits, readout
    chosen on the HAM10000 validation split) and then evaluated on the official ISIC 2018 Task 3 test set (1,512
    dermoscopy images with released labels), which no earlier analysis had used. This covers every backbone and
    every non-control condition (ImageNet, all source runs, the PlantVillage ablations once trained).
(2) More seeds for the screen's one robust gain (DINO ViT-S, PlantVillage -> HAM10000). Source seeds 3-5 for
    PlantVillage and Food-101 make that comparison rest on 6 training seeds (the screen used 3). Seeds 3-5 are
    trained for the three PlantVillage ablations as well (train_extra tasks 6-14), and for the other DINO ViT-S
    controls in EXTRA_SOURCES.
(3) Mechanism, with the ISIC 2018 Task 2 dermoscopic-attribute masks for 2,594 images (globules, milia-like cysts,
    negative network, pigment network, streaks). An image has an attribute if any pixel of its mask is set.
    (a) Linear probes. Does source training make these attributes more linearly decodable (5-fold CV AUROC)?
    (b) LEACE (Belrose et al. 2023, closed form). Erase the attribute directions, fitted on the ISIC Task 2 features
        of each network, from its HAM10000 features and rerun the few-shot evaluation. Compare the change in the
        PlantVillage gain with that from erasing as many random directions.

Steps:
  cache --target isic_test|isic_attr      uint8 224 px crops + index (CPU; after the download job)
  train_extra --task i                    vits_dino x EXTRA_SOURCES (plant, food, 3 ablations, 2 edge controls,
                                          COIL-100, 2 label controls) x seeds 3-5 (GPU; i in 0-29)
  extract --task i                        features of every condition for isic_test / isic_attr, and of the extra
                                          seeds on HAM10000 (GPU; one backbone per task, i in 0-4)
  evaluate_extra                          few-shot predictions on HAM10000 for the extra seeds (CPU)
  external --task i                       HAM10000-trained few-shot classifiers -> ISIC 2018 test (CPU; i in 0-4)
  probes                                  attribute probes (CPU)
  leace                                   attribute erasure vs random erasure (CPU)
  summarize                               -> outputs/credibility_checks/summary.txt (CPU)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P    # noqa: E402
import second_pilot as Q   # noqa: E402
import source_screen as S1  # noqa: E402
from common import bootstrap as _BS, data as _D, features as _F, fewshot as _FS  # noqa: E402
from common.data import ATTRS, HAM_CLASSES, ISIC, isic_table  # noqa: E402
from common.fewshot import ext_job as _ext_job, fit_predict_ext as _fit_predict_ext  # noqa: E402

OUT = P.ROOT / "outputs" / "credibility_checks"
EXTRA_SEEDS = [3, 4, 5]
EXTRA_BACKBONE, EXTRA_SOURCES = ("vits_dino", ["plant", "food"] + S1.ABLATIONS + S1.EDGE_CONTROLS + S1.OBJECT_CONTROLS
                                  + S1.LABEL_CONTROLS)
N_RANDOM = 10                       # random-direction erasures per network for the LEACE control


def extra_conditions(b):
    return [f"{s}_s{t}" for s in EXTRA_SOURCES for t in EXTRA_SEEDS] if b == EXTRA_BACKBONE else []


def base_conditions(b):
    """Non-control conditions that exist (a run counts once its checkpoint exists)."""
    if b in S1.REF_BACKBONES:
        return ["imagenet"]
    runs = [f"{s}_s{t}" for s in S1.SOURCES for t in S1.SEEDS] + extra_conditions(b)
    return ["imagenet"] + [c for c in runs if (S1.OUT / b / "ckpt" / f"{c}.pt").exists()]


# ---------------------------------------------------------------- features
def extract(b):
    for t in ["isic_test", "isic_attr"]:
        extract_conditions(b, t, base_conditions(b))
    if extra_conditions(b):
        extract_conditions(b, "ham", [c for c in extra_conditions(b) if (S1.OUT / b / "ckpt" / f"{c}.pt").exists()])


def evaluate_extra():
    """Few-shot predictions on HAM10000 for the extra seeds, with the screen's splits, shots and code."""
    evaluate_conditions(EXTRA_BACKBONE, "ham", extra_conditions(EXTRA_BACKBONE))


# ---------------------------------------------------------------- probes and LEACE
def probe_readouts(b):
    return ["cat", S1.last(b)] + (["cls"] if S1.is_vit(b) else [])


def _probe_job(path, b, labels):
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    warnings.filterwarnings("ignore")
    F = np.load(path)
    out = {}
    for r in probe_readouts(b):
        X, dims = S1.readout(F, r, b)
        for a, z in labels.items():
            aucs = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, z):
                mu, sd = X[tr].mean(0), X[tr].std(0)
                sd[sd < 1e-8] = 1.0
                clf = LogisticRegression(C=0.1, max_iter=3000).fit((X[tr] - mu) / sd, z[tr])
                aucs.append(roc_auc_score(z[te], clf.decision_function((X[te] - mu) / sd)))
            out[r, a] = float(np.mean(aucs))
    return out


def probes():
    from joblib import Parallel, delayed
    tab, _ = load_isic("isic_attr")
    labels = {a: tab[a].values for a in ATTRS}
    jobs = [(b, c) for b in S1.ALL_BACKBONES for c in base_conditions(b)
            if (OUT / b / "isic_attr" / f"feats_{c}.npz").exists()]
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_probe_job)(OUT / b / "isic_attr" / f"feats_{c}.npz", b, labels) for b, c in jobs)
    rows = [dict(backbone=b, cond=c, family=S1.family(c), readout=r, attribute=a, auroc=v)
            for (b, c), res in zip(jobs, out) for (r, a), v in res.items()]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "probes.csv", index=False)
    print("probes:", len(rows), "rows")


def leace_fit(X, Z):
    """Closed-form LEACE eraser (Belrose et al. 2023): x -> x - W+ P W (x - mu), with W the whitening transform of
    X and P the orthogonal projection onto the column space of W Sigma_XZ. Returns (mu, M) with x' = x - (x - mu) M."""
    mu = X.mean(0)
    Xc = X - mu
    cov = Xc.T @ Xc / len(X)
    evals, evecs = np.linalg.eigh(cov)
    keep = evals > evals.max() * 1e-8
    W = (evecs[:, keep] / np.sqrt(evals[keep])) @ evecs[:, keep].T            # Sigma^{-1/2}
    Wp = (evecs[:, keep] * np.sqrt(evals[keep])) @ evecs[:, keep].T           # Sigma^{1/2}
    sxz = Xc.T @ (Z - Z.mean(0)) / len(X)
    u, s, _ = np.linalg.svd(W @ sxz, full_matrices=False)
    u = u[:, s > s.max() * 1e-8]
    return mu, (Wp @ u @ u.T @ W).T


def leace_random(X, rank, rng):
    """Same oblique form with a random rank-r subspace of the whitened space (control)."""
    mu = X.mean(0)
    Xc = X - mu
    cov = Xc.T @ Xc / len(X)
    evals, evecs = np.linalg.eigh(cov)
    keep = evals > evals.max() * 1e-8
    W = (evecs[:, keep] / np.sqrt(evals[keep])) @ evecs[:, keep].T
    Wp = (evecs[:, keep] * np.sqrt(evals[keep])) @ evecs[:, keep].T
    u, _ = np.linalg.qr(rng.standard_normal((X.shape[1], rank)))
    return mu, (Wp @ u @ u.T @ W).T


def _leace_job(attr_path, ham_path, Z, b, r, splits, y, ks, n_random):
    """Few-shot evaluation on HAM10000 features after (i) no erasure, (ii) attribute erasure, (iii) n_random random
    erasures of the same rank. Erasers are fitted on the ISIC Task 2 features of the same network. Runs in a worker
    process, so everything it needs is passed in."""
    import warnings
    warnings.filterwarnings("ignore")
    Xa, _ = S1.readout(np.load(attr_path), r, b)
    Xh, dims = S1.readout(np.load(ham_path), r, b)
    erasers = {"none": None, "attributes": leace_fit(Xa, Z)}
    rng = np.random.RandomState(0)
    for i in range(n_random):
        erasers[f"random{i}"] = leace_random(Xa, Z.shape[1], rng)
    res = {}
    for name, er in erasers.items():
        X = Xh if er is None else Xh - (Xh - er[0]) @ er[1]
        for sp, split in splits.items():
            for k in ks:
                preds = [Q.fit_predict(X, y, idx, [split["te"]], dims)[0].astype(np.int8) for idx in split["shots"][k]]
                res[f"{name}|{sp}|{k}"] = np.stack(preds)
    return res


def leace():
    from joblib import Parallel, delayed
    tab, _ = S1.load_target("ham")
    y, g, nc = tab["y"].values, tab["group"].values, 7
    splits = S1.make_splits(y, g, nc)
    jobs = []
    for b, r in [(EXTRA_BACKBONE, "cls"), ("rn50_sup", "cat")]:
        for c in base_conditions(b):
            if S1.family(c) in ("imagenet", "plant", "food") and (OUT / b / "isic_attr" / f"feats_{c}.npz").exists():
                if not (OUT / b / "leace" / f"{c}.npz").exists():
                    jobs.append((b, c, r))
    print("leace jobs:", len(jobs), flush=True)
    Z = load_isic("isic_attr")[0][ATTRS].values.astype(float)
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_leace_job)(OUT / b / "isic_attr" / f"feats_{c}.npz", S1.OUT / b / "ham" / f"feats_{c}.npz", Z, b, r,
                            splits, y, S1.KS, N_RANDOM) for b, c, r in jobs)
    for (b, c, r), res in zip(jobs, out):
        (OUT / b / "leace").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / b / "leace" / f"{c}.npz", readout=r, **res)


# ---------------------------------------------------------------- summary
def summarize():
    L = ["Leaves to Lesions -- stage 4: credibility checks.", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    # (1) external test
    ext_rows, abl_rows = [], []
    if (OUT / "cache" / "isic_test_index.csv").exists():
        tab, _ = load_isic("isic_test")
        ye = tab["y"].values
        for b in S1.ALL_BACKBONES:
            d = OUT / b / "isic_test"
            conds = [c for c in base_conditions(b) if (d / f"ext_{c}.npz").exists()]
            if "imagenet" not in conds:
                continue
            E = {c: np.load(d / f"ext_{c}.npz") for c in conds}
            fams = sorted({S1.family(c) for c in conds} - {"imagenet"}, key=lambda f: S1.SOURCES.index(f) if f in S1.SOURCES else 99)
            seeds_of = {f: sorted(int(c.rsplit("_s", 1)[1]) for c in conds if S1.family(c) == f) for f in fams}
            for mode in ["best", S1.last(b)]:
                for k in S1.KS + ["mean"]:
                    ks = S1.KS if k == "mean" else [k]
                    cb = lambda c, sp: np.mean([(E[c][f"{mode}|{sp}|{kk}"] == ye[None]).mean(0) for kk in ks], 0)
                    B0 = _boot_ext(len(ye), ye, [0])
                    base = 100 * np.mean([B0.ba(cb("imagenet", sp), sp) for sp in S1.SPLITS])
                    ext_rows.append(dict(backbone=b, family="imagenet", mode=mode, k=k, ba=base, gain=np.nan, lo=np.nan,
                                         hi=np.nan, seeds=0))
                    for f in fams:
                        sd = seeds_of[f]
                        if len(sd) < 2:
                            continue
                        B = _boot_ext(len(ye), ye, sd)
                        gg, lo, hi, cells = B.gain(lambda t_, sp: cb(f"{f}_s{t_}", sp) - cb("imagenet", sp))
                        ext_rows.append(dict(backbone=b, family=f, mode=mode, k=k,
                                             ba=100 * np.mean([B.ba(cb(f"{f}_s{t_}", sp), sp) for t_ in sd for sp in S1.SPLITS]),
                                             gain=100 * gg, lo=100 * lo, hi=100 * hi, seeds=len(sd),
                                             cells_pos=int(sum(x > 0 for x in cells))))
            if b == EXTRA_BACKBONE and "plant" in fams:
                cbm = lambda c, sp: np.mean([(E[c][f"best|{sp}|{kk}"] == ye[None]).mean(0) for kk in S1.KS], 0)
                for f in [f for f in fams if f in S1.ABLATIONS + S1.EDGE_CONTROLS]:
                    sd = sorted(set(seeds_of[f]) & set(seeds_of["plant"]))
                    if len(sd) < 2:
                        continue
                    gg, lo, hi, cells = _boot_ext(len(ye), ye, sd).gain(
                        lambda t_, sp: cbm(f"{f}_s{t_}", sp) - cbm(f"plant_s{t_}", sp))
                    abl_rows.append(dict(ablation=f, seeds=len(sd), minus_plant=100 * gg, lo=100 * lo, hi=100 * hi,
                                         cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
        ext = pd.DataFrame(ext_rows)
        ext.to_csv(OUT / "external.csv", index=False)
        if not ext.empty:
            L.append("(1) Untouched test set: few-shot classifiers trained on HAM10000 shots (stage 1 splits, readout "
                     "chosen on HAM10000 validation) tested on the official ISIC 2018 Task 3 test set (1,512 images). "
                     "Source minus ImageNet, mean over k (points, 95% CI over seeds x shot sets x test images):\n")
            g = ext[(ext.k == "mean") & (ext.family != "imagenet")]
            g = g.assign(txt=[f"{r.gain:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] ({r.seeds} seeds)" for r in g.itertuples()])
            L.append(g.pivot_table(index=["backbone", "mode"], columns="family", values="txt", aggfunc="first").to_string())
            L.append("\nBalanced accuracy (%) on the ISIC 2018 test set, best readout:\n")
            L.append(ext[(ext["mode"] == "best")].pivot_table(index=["backbone", "k"], columns="family", values="ba").round(1).to_string())
        if abl_rows:
            L.append("\nISIC 2018 test set, DINO ViT-S: PlantVillage ablation minus intact PlantVillage (best readout, mean "
                     "over k, paired by seed):\n")
            L.append(pd.DataFrame(abl_rows).round(2).to_string(index=False))
    # (2) extra seeds on HAM10000
    b = EXTRA_BACKBONE
    d = S1.OUT / b / "ham"
    allseeds = S1.SEEDS + EXTRA_SEEDS
    srcs = [s for s in EXTRA_SOURCES if all((d / f"preds_{s}_s{t}.npz").exists() for t in allseeds)]
    if {"plant", "food"} <= set(srcs):
        tab, _ = S1.load_target("ham")
        y, g = tab["y"].values, tab["group"].values
        S = {c: np.load(d / f"preds_{c}.npz") for c in ["imagenet"] + [f"{s}_s{t}" for s in srcs for t in allseeds]}
        te = {sp: S["imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
        yte = {sp: y[te[sp]] for sp in S1.SPLITS}
        gidx = {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}
        B = BootS(yte, gidx, 7, allseeds)

        def cbh(c, sp, k):
            r = max(S1.readouts(b), key=lambda r: S[c][f"{r}|{sp}|{k}|val_ba"].mean())
            return (S[c][f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]).mean(0)

        rows = []
        abl = [s for s in srcs if s in S1.ABLATIONS + S1.EDGE_CONTROLS]
        for a, c0 in ([("plant", "imagenet"), ("food", "imagenet"), ("plant", "food")]
                      + [(s, "imagenet") for s in abl] + [(s, "plant") for s in abl]):
            for k in S1.KS + ["mean"]:
                ks = S1.KS if k == "mean" else [k]
                gg, lo, hi, cells = B.gain(lambda t_, sp: np.mean([cbh(f"{a}_s{t_}", sp, kk) -
                                                                   cbh(c0 if c0 == "imagenet" else f"{c0}_s{t_}", sp, kk)
                                                                   for kk in ks], 0))
                per_seed = [100 * np.mean([B.ba(np.mean([cbh(f"{a}_s{t_}", sp, kk) - (cbh(c0, sp, kk) if c0 == "imagenet" else cbh(f"{c0}_s{t_}", sp, kk)) for kk in ks], 0), sp) for sp in S1.SPLITS]) for t_ in allseeds]
                rows.append(dict(comparison=f"{a} - {c0}", k=k, gain=100 * gg, lo=100 * lo, hi=100 * hi,
                                 cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}",
                                 per_seed=" / ".join(f"{v:+.1f}" for v in per_seed)))
        rep = pd.DataFrame(rows)
        rep.to_csv(OUT / "extra_seeds.csv", index=False)
        L.append(f"\n(2) DINO ViT-S on HAM10000 with 6 training seeds (0-5) per source (stage 1 used 0-2): {srcs}\n")
        L.append(rep.round(2).to_string(index=False))
    # (3a) probes
    if (OUT / "probes.csv").exists():
        pr = pd.read_csv(OUT / "probes.csv")
        pm = pr.groupby(["backbone", "readout", "family", "attribute"]).auroc.mean().unstack("attribute")
        pm["mean"] = pm.mean(1)
        L.append("\n(3a) Linear probes for ISIC 2018 Task 2 dermoscopic attributes (5-fold CV AUROC, mean over seeds):\n")
        L.append(pm.round(3).to_string())
    # (3b) LEACE
    rows = []
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    for b in [EXTRA_BACKBONE, "rn50_sup"]:
        d = OUT / b / "leace"
        if not (d / "imagenet.npz").exists():
            continue
        Lz = {p.stem: np.load(p) for p in d.glob("*.npz")}
        te = {sp: np.load(S1.OUT / b / "ham" / "preds_imagenet.npz")[f"split|{sp}|te"] for sp in S1.SPLITS}
        yte = {sp: y[te[sp]] for sp in S1.SPLITS}
        B0 = S1.Boot(yte, {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}, 7)
        erasers = ["none", "attributes"] + [f"random{i}" for i in range(N_RANDOM)]
        for fam in ["plant", "food"]:
            seeds = sorted(int(c.rsplit("_s", 1)[1]) for c in Lz if S1.family(c) == fam)
            if not seeds:
                continue
            for er in erasers:
                gains = []
                for k in S1.KS:
                    for t_ in seeds:
                        for sp in S1.SPLITS:
                            a = (Lz[f"{fam}_s{t_}"][f"{er}|{sp}|{k}"] == yte[sp][None]).mean(0)
                            c0 = (Lz["imagenet"][f"{er}|{sp}|{k}"] == yte[sp][None]).mean(0)
                            gains.append(B0.ba(a - c0, sp))
                rows.append(dict(backbone=b, source=fam, eraser=er, gain=100 * np.mean(gains), seeds=len(seeds)))
    if rows:
        le = pd.DataFrame(rows)
        le.to_csv(OUT / "leace.csv", index=False)
        summ = []
        for (b, f), grp in le.groupby(["backbone", "source"]):
            none = grp[grp.eraser == "none"].gain.item(); att = grp[grp.eraser == "attributes"].gain.item()
            rnd = grp[grp.eraser.str.startswith("random")].gain
            summ.append(dict(backbone=b, source=f, gain_no_erasure=none, gain_after_attribute_erasure=att,
                             random_erasure_mean=rnd.mean(), random_erasure_min=rnd.min(), random_erasure_max=rnd.max(),
                             attribute_drop=none - att, random_drop_mean=none - rnd.mean(),
                             frac_random_dropping_more=float((none - rnd >= none - att).mean())))
        L.append("\n(3b) LEACE: source minus ImageNet on HAM10000 (points, mean over k, seeds, splits) before and after "
                 "erasing the 5 dermoscopic-attribute directions, vs erasing 5 random directions (10 draws):\n")
        L.append(pd.DataFrame(summ).round(2).to_string(index=False))
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
def target_dir(b, t):
    return _D.target_dir(b, t, S1.OUT, OUT)


def cache(t):
    _D.cache_isic(t, OUT)


def load_isic(t):
    return _D.load_isic(t, OUT)


def extract_conditions(b, t, conds):
    tab, images = (S1.load_target(t) if t in S1.TARGETS else load_isic(t))
    _F.extract(b, f"{b} {t}", conds, tab, images, target_dir(b, t), S1.build)


def evaluate_conditions(b, t, conds):
    """The screen's evaluate step for an explicit list of conditions. Finished conditions are skipped."""
    tab, _ = S1.load_target(t)
    y, g, nc = tab["y"].values, tab["group"].values, S1.n_classes(t)
    _FS.evaluate(b, t, conds, y, nc, S1.make_splits(y, g, nc), S1.OUT / b / t, S1.KS)


def external(b, conds=None):
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    _FS.external(b, conds or base_conditions(b), S1.OUT / b / "ham", OUT / b / "isic_test", S1.make_splits(y, g, 7),
                 y, S1.KS)


class BootS(_BS.Boot):
    """The screen's hierarchical bootstrap with an explicit list of training seeds."""
    def __init__(self, yte, gidx, nc, seeds):
        super().__init__(yte, gidx, nc, seeds, S1.SPLITS)


def _boot_ext(n_test, y_ext, seeds):
    """Bootstrap for the ISIC 2018 test set over seeds, shot sets (5 splits) and test images."""
    return _BS.boot_ext(n_test, y_ext, seeds, S1.SPLITS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cache", "train_extra", "extract", "evaluate_extra", "external", "probes", "leace",
                                     "summarize"])
    ap.add_argument("--target", choices=["isic_test", "isic_attr"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "cache":
        cache(a.target if a.task is None else ["isic_test", "isic_attr"][a.task])
    elif a.step == "train_extra":
        s, t = [(s, t) for s in EXTRA_SOURCES for t in EXTRA_SEEDS][a.task]
        S1.train(EXTRA_BACKBONE, s, t)
    elif a.step == "extract":
        extract(S1.ALL_BACKBONES[a.task])
    elif a.step == "evaluate_extra":
        evaluate_extra()
    elif a.step == "external":
        external(S1.ALL_BACKBONES[a.task])
    elif a.step == "probes":
        probes()
    elif a.step == "leace":
        leace()
    else:
        summarize()
