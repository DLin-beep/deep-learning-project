"""Do better few-shot classifiers change the paper's Tables 1 and 3?

Eight classifiers run on the features already cached, with the paper's splits, shots, readout choice and
balanced accuracy. Nothing is trained. The script also fetches the ISIC Archive's lesion IDs, so that the ISIC
intervals resample lesions, and checks that no ISIC 2018 test lesion is also a HAM10000 lesion. The tests and decision
rules were fixed before any code.

Classifiers:
  lr      the paper's logistic regression (C = 0.1), refit to keep its logits. It must reproduce the stored predictions.
  ncm     nearest class mean (Euclidean)
  lda     sklearn's LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), solved exactly in low rank
  jsncm   nearest class mean and LDA with the class means shrunk toward their grand mean (Efron-Morris, per feature)
  jslda
  cache   Tip-Adapter's training-free cache term added to LR's logits, with (a, beta) chosen on validation
  dc      distribution calibration (Yang et al. 2021), with base statistics from 130 classes of the screen's sources
  atim    alpha-TIM (Veilleux et al. 2021). It is transductive, so it is reported apart from the others.
Every classifier sees the paper's features (common.heads), z-scored with the shots and with each stage weighted equally
in the concatenation.

Steps:
  selftest            the classifiers and the bootstrap on small synthetic arrays (CPU, seconds)
  refit --task i      lr, ncm, lda, jsncm, jslda and cache on one task (CPU; i in 0-14)
  base_cache          the 13,000 base images of distribution calibration, at 224 px (CPU)
  base --task i       base-image features of one backbone's networks (GPU; i in 0-3)
  dc --task i         distribution calibration on one task (CPU; i in 0-14)
  atim_alpha          alpha-TIM's alpha for every backbone x target, on validation (GPU)
  atim --task i       alpha-TIM on one task (GPU; i in 0-14)
  episodes --task i   BSCD-FSL episodes (5-way, 1 and 5 shots, 15 queries) for one dataset x backbone (CPU; i in 0-10)
  lesions             ISIC Archive lesion IDs of the ISIC 2018 test and training images. It downloads metadata, so it
                      runs only with E10_ALLOW_DOWNLOAD=1.
  summarize           -> outputs/classifiers/summary.txt (CPU)

A task is one backbone x target of Table 1. DINO ViT-S on HAM10000 also predicts the ISIC 2018 test set for Table 3,
so it is split into four tasks by condition. Every output folder gets a manifest (code version, this file's hash,
configuration, environment).

E10_QUICK=1 runs a smoke test (three small tasks, one split, two draws) into outputs/classifiers/quick.
"""
import argparse
import collections
import hashlib
import itertools
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[2]
for _d in [_ROOT] + sorted(p for p in (_ROOT / "experiments").iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # common/, then every experiment folder
    sys.path.insert(0, str(_d))
import source_screen as S1      # noqa: E402  (the paper's backbones, sources, seeds and networks)
import credibility_checks as S4      # noqa: E402
from common import bootstrap as _BS, data as _D, episodes as _EP, features as _F  # noqa: E402
from common.backbones import build, family, last, readouts  # noqa: E402
from common.bootstrap import N_BOOT, Boot, boot_ext, isic_units as _isic_units  # noqa: E402
from common.data import DATA, TARGETS, cpus, device, load_isic, load_target, n_classes  # noqa: E402
from common.episodes import N_QUERY, N_WAY, SETS as EPISODE_SETS, SHOTS as EPISODE_SHOTS  # noqa: E402
from common.heads import (ATIM_ITERS, ATIM_LR, ATIM_TEMP, C_LR, CACHE_A, CACHE_BETA, DC_ALPHA, DC_PER_CLASS,  # noqa: E402
                          DC_TOP, DCBase, atim_predict, balanced_acc, best_readout, dc_draw, dc_predict, fit_predict,
                          inductive, js_means, lda_solver, lr_fit, nearest, readout, standardizer as prep, unit)
from common.paths import OUT_S1, OUT_S4, ROOT, code_version  # noqa: E402
from common.splits import KS, REPEATS, SPLITS as ALL_SPLITS, make_splits  # noqa: E402

QUICK = os.environ.get("E10_QUICK") == "1"
OUT = ROOT / "outputs" / "classifiers" / ("quick" if QUICK else "")
LESIONS = ROOT / "outputs" / "classifiers" / "isic_lesions.csv"
SPLITS = ALL_SPLITS[:1] if QUICK else ALL_SPLITS
DRAWS = 2 if QUICK else REPEATS
T1_SOURCES, T1_SEEDS = S1.MAIN_SOURCES, S1.SEEDS                   # Table 1: 4 sources, seeds 0-2
T3_B = "vits_dino"                                                  # Table 3: DINO ViT-S on ISIC, seeds 0-5
T3_SOURCES = ["plant", "plant_disease2", "plant_species", "plant_gray", "plant_blur", "plant_shuf", "coil", "food"]
T3_SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
REFIT = ["lr", "ncm", "lda", "jsncm", "jslda", "cache"]
INDUCTIVE = REFIT + ["dc"]
SIMPLER = ["ncm", "jsncm", "lda", "jslda", "lr", "cache", "dc"]      # tie order of the default-head rule
NAMES = {"lr": "LR", "ncm": "NCM", "lda": "LDA", "jsncm": "JS-NCM", "jslda": "JS-LDA", "cache": "cache + LR",
         "dc": "DC", "atim": "alpha-TIM"}
DC_BASE_N = 10 if QUICK else 100
ATIM_ALPHAS, ATIM_K = [2.0, 5.0, 10.0], 20
N_EPISODES = 20 if QUICK else 600
ISIC_API = "https://api.isic-archive.com/api/v2/images/search/?collections={}&limit=100"
CONFIG = dict(quick=QUICK, splits=SPLITS, draws=DRAWS, ks=KS, c_lr=C_LR, cache_a=CACHE_A, cache_beta=CACHE_BETA,
              dc_top=DC_TOP, dc_alpha=DC_ALPHA, dc_per_class=DC_PER_CLASS, dc_base_n=DC_BASE_N, atim_alphas=ATIM_ALPHAS,
              atim_iters=ATIM_ITERS, atim_lr=ATIM_LR, atim_temp=ATIM_TEMP, atim_k=ATIM_K, n_way=N_WAY,
              n_query=N_QUERY, n_episodes=N_EPISODES, episode_shots=EPISODE_SHOTS, n_boot=N_BOOT)


# ---------------------------------------------------------------- tasks
def t1_conds():
    return ["imagenet"] + [f"{s}_s{t}" for s in T1_SOURCES for t in T1_SEEDS]


def t3_conds():
    return ["imagenet"] + [f"{s}_s{t}" for s in T3_SOURCES for t in T3_SEEDS]


def tasks():
    """(backbone, target, conditions, ISIC too) for every refit, dc and atim task."""
    if QUICK:
        return [("rn50_sup", "ham", ["imagenet", "plant_s0"], False),
                ("rn50_sup", "cxr", ["imagenet", "plant_s0"], False),
                (T3_B, "ham", ["imagenet", "plant_s0", "plant_disease2_s0"], True)]
    out = []
    for b, t in itertools.product(S1.BACKBONES, TARGETS):
        if (b, t) == (T3_B, "ham"):
            conds = t1_conds() + [c for c in t3_conds() if c not in t1_conds()]
            out += [(b, t, conds[i::4], True) for i in range(4)]
        else:
            out.append((b, t, t1_conds(), False))
    return out


def pairs():
    return sorted({(b, t) for b, t, _, _ in tasks()}, key=lambda p: (S1.BACKBONES.index(p[0]), TARGETS.index(p[1])))


def networks(b):
    """Every network of backbone b in any task, in task order."""
    out = []
    for bb, _, conds, _ in tasks():
        out += [c for c in conds if bb == b and c not in out]
    return out


def episode_tasks():
    """(backbone, dataset, conditions) for the BSCD-FSL episodes. ISIC is HAM10000, as in the benchmark, and ChestX is
    our ChestX-ray14 cache."""
    out = []
    for t in EPISODE_SETS:
        for b in S1.BACKBONES:
            conds = [c for c in networks(b) if t == "ham" or c in t1_conds()]
            if (b, t) not in pairs() or not conds:
                continue
            n = 4 if (b, t) == (T3_B, "ham") and not QUICK else 1
            out += [(b, t, conds[i::n]) for i in range(n)]
    return out


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


# ---------------------------------------------------------------- files
def feats(b, t, c):
    """Cached features, in source_screen for HAM10000, DDR and ChestX-ray14 (with DINO ViT-S's extra seeds) and in credibility_checks for
    ISIC."""
    return (OUT_S4 / b / "isic_test" if t == "isic" else OUT_S1 / b / t) / f"feats_{c}.npz"


def saved(kind, b, t, c):
    return OUT / b / t / f"{kind}_{c}.npz"


def save(path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)


def target(t):
    """Labels, groups, classes, and the paper's splits and shots (make_splits) of a screen target."""
    tab, _ = load_target(t)
    y, g, nc = tab["y"].values, tab["group"].values, n_classes(t)
    return y, g, nc, make_splits(y, g, nc)


def manifest(step, task=None, dest=None, **extra):
    """Save the code version, this file's hash, the configuration and the environment with every output, in
    dest/manifests (OUT by default)."""
    from importlib import metadata
    versions = {}
    for p in ["numpy", "scipy", "scikit-learn", "pandas", "torch", "timm", "joblib"]:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    m = dict(step=step, task=task, code_version=code_version(),
             script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), config=CONFIG,
             python=platform.python_version(), packages=versions, host=platform.node(),
             slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
             finished=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
    d = (dest or OUT) / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    name = step if task is None else f"{step}_{task}"
    json.dump(m, open(d / f"{name}.json", "w"), indent=1, default=str)


# ---------------------------------------------------------------- refit and dc (CPU, one task at a time)
def _refit_job(b, t, c, r, splits, y, nc, ext):
    """lr, ncm, lda, jsncm, jslda and cache for one condition and readout, in a worker process (everything it needs is
    passed in). The cache term's (a, beta) is chosen on the mean validation accuracy over the draws."""
    import warnings
    warnings.filterwarnings("ignore")
    X, dims = readout(np.load(feats(b, t, c)), r, b)
    Xe = readout(np.load(feats(b, "isic", c)), r, b)[0] if ext else None
    old_path, old_ext_path = OUT_S1 / b / t / f"preds_{c}.npz", OUT_S4 / b / "isic_test" / f"ext_{c}.npz"
    old = np.load(old_path) if old_path.exists() else None
    old_ext = np.load(old_ext_path) if ext and r == last(b) and old_ext_path.exists() else None
    grid = list(itertools.product(CACHE_A, CACHE_BETA))
    res, agree = {}, []
    for sp in SPLITS:
        val, te = splits[sp]["val"], splits[sp]["te"]
        evals = [X[val], X[te]] + ([Xe] if ext else [])
        for k in KS:
            ba = {n: [] for n in REFIT[:-1] + grid}
            pt = {n: [] for n in REFIT[:-1] + grid}
            pe = {n: [] for n in REFIT[:-1] + grid}
            jsb = []
            for idx in splits[sp]["shots"][k][:DRAWS]:
                o = inductive(X[idx], y[idx], evals, nc, k, dims)
                for n in REFIT[:-1] + grid:
                    p = o["cache"][n] if isinstance(n, tuple) else o[n]
                    ba[n].append(balanced_acc(p[0], y[val], nc))
                    pt[n].append(p[1])
                    pe[n] += p[2:]
                jsb.append(o["js_b"])
            best = max(grid, key=lambda g: np.mean(ba[g]))
            for n in REFIT:
                src = best if n == "cache" else n
                res[f"{n}|{r}|{sp}|{k}|val_ba"] = np.array(ba[src])
                res[f"{n}|{r}|{sp}|{k}|te"] = np.stack(pt[src]).astype(np.int8)
                if ext:
                    res[f"{n}|{r}|{sp}|{k}|ext"] = np.stack(pe[src]).astype(np.int8)
            res[f"cache|{r}|{sp}|{k}|ab"] = np.array(best, float)
            res[f"jsb|{r}|{sp}|{k}"] = np.array(jsb)
            if old is not None:
                agree.append(float((res[f"lr|{r}|{sp}|{k}|te"] == old[f"{r}|{sp}|{k}|test_pred"][:DRAWS]).mean()))
            if old_ext is not None:
                agree.append(float((res[f"lr|{r}|{sp}|{k}|ext"] == old_ext[f"{r}|{sp}|{k}"][:DRAWS]).mean()))
    res[f"check|{r}|lr_agree"] = np.array(min(agree) if agree else np.nan)
    return c, r, res


def _dc_job(b, t, c, r, splits, y, nc, ext):
    """Distribution calibration for one condition and readout (a worker process). The draws of the calibrated
    distributions use the same random numbers for every network (seeded by split, k and draw)."""
    import warnings
    warnings.filterwarnings("ignore")
    Fb = np.load(OUT / b / "dc_base" / f"feats_{c}.npz")
    Xb, dims = readout(Fb, r, b)
    X = readout(np.load(feats(b, t, c)), r, b)[0]
    Xe = readout(np.load(feats(b, "isic", c)), r, b)[0] if ext else None
    nonneg = bool((Xb >= 0).all() and (X >= 0).all() and (Xe is None or (Xe >= 0).all()))
    base = DCBase(Xb, Fb["y"], nonneg)
    res = {f"tukey|{r}": np.array(nonneg)}
    for sp in SPLITS:
        val, te = splits[sp]["val"], splits[sp]["te"]
        evals = [X[val], X[te]] + ([Xe] if ext else [])
        for k in KS:
            ba, pt, pe = [], [], []
            for di, idx in enumerate(splits[sp]["shots"][k][:DRAWS]):
                o = dc_predict(base, X[idx], y[idx], evals, nc, k, dims, np.random.default_rng([2026, sp, k, di]))
                ba.append(balanced_acc(o[0], y[val], nc))
                pt.append(o[1])
                pe += o[2:]
            res[f"dc|{r}|{sp}|{k}|val_ba"] = np.array(ba)
            res[f"dc|{r}|{sp}|{k}|te"] = np.stack(pt).astype(np.int8)
            if ext:
                res[f"dc|{r}|{sp}|{k}|ext"] = np.stack(pe).astype(np.int8)
    return c, r, res


def run_task(kind, job, task):
    """refit or dc for one task, with every condition x readout in parallel. A condition is saved once all its readouts
    are done, and finished conditions are skipped."""
    from joblib import Parallel, delayed
    b, t, conds, ext = tasks()[task]
    y, _, nc, splits = target(t)
    todo = [c for c in conds if not saved(kind, b, t, c).exists()]
    jobs = sorted([(c, r) for c in todo for r in readouts(b)], key=lambda j: j[1] != "cat")    # slowest first
    need = {c: len(readouts(b)) for c in todo}
    print(f"{kind} {b} {t}: {len(todo)} conditions, {len(jobs)} jobs on {cpus()} cpus", flush=True)
    t0, per = time.time(), {}
    for c, r, res in Parallel(n_jobs=cpus(), verbose=2, return_as="generator_unordered")(
            delayed(job)(b, t, c, r, splits, y, nc, ext and feats(b, "isic", c).exists()) for c, r in jobs):
        per.setdefault(c, {}).update(res)
        need[c] -= 1
        if need[c] == 0:
            out = per.pop(c)
            out.update({f"split|{sp}|te": splits[sp]["te"] for sp in SPLITS})
            save(saved(kind, b, t, c), out)
            print(f"{kind} {b} {t} {c}: done at {time.time() - t0:.0f}s", flush=True)
    manifest(kind, task, backbone=b, target=t, conditions=conds, seconds=round(time.time() - t0))


# ---------------------------------------------------------------- distribution calibration's base set
def base_items():
    """The distribution-calibration base set, DC_BASE_N images from each class of PlantVillage (38 classes), Food-101
    (38), NCT-CRC-HE-100K (9) and DTD (45). Images that no source run of seeds 0-5 trained on come first, and a class
    with too few is filled with images a run trained on (DTD's runs use every image). Returns [(path or bytes, label)],
    the class names and the per-class counts."""
    rng = random.Random(0)
    items, classes, counts = [], [], []

    def add(source, name, free, used):
        pick = rng.sample(free, min(DC_BASE_N, len(free)))
        pick += rng.sample(used, min(DC_BASE_N - len(pick), len(used)))
        items.extend((src, len(classes)) for src in pick)
        counts.append(dict(source=source, cls=name, label=len(classes), unused=min(DC_BASE_N, len(free)), n=len(pick)))
        classes.append(f"{source}:{name}")

    roots = {"plant": DATA / "plantvillage" / "repo" / "raw" / "segmented", "histo": DATA / "nct" / "NCT-CRC-HE-100K",
             "dtd": DATA / "dtd" / "dtd" / "images"}
    files = lambda root, name: sorted(str(p) for p in (root / name).iterdir() if p.suffix.lower() in S1.IMG_EXTS)
    used = {f for t in T3_SEEDS for f, _ in S1.source_items("plant", random.Random(t))[0]}
    for name in S1._class_dirs(roots["plant"]):
        fs = files(roots["plant"], name)
        add("plant", name, [f for f in fs if f not in used], [f for f in fs if f in used])
    used = {hashlib.md5(src).hexdigest() for t in T3_SEEDS for src, _ in S1.source_items("food", random.Random(t))[0]}
    df = pd.concat([pd.read_parquet(p) for p in sorted((DATA / "food101").glob("*.parquet"))])
    free, taken = collections.defaultdict(list), collections.defaultdict(list)
    for img, lab in zip(df["image"], df["label"]):
        (taken if hashlib.md5(img["bytes"]).hexdigest() in used else free)[int(lab)].append(img["bytes"])
    for lab in sorted(random.Random(0).sample(sorted(l for l in free if len(free[l]) >= DC_BASE_N), 38)):
        add("food", str(lab), free[lab], taken[lab])
    used = {f for t in T3_SEEDS for f, _ in S1.source_items("histo", random.Random(t))[0]}
    for name in S1._class_dirs(roots["histo"]):
        fs = files(roots["histo"], name)
        add("histo", name, [f for f in fs if f not in used], [f for f in fs if f in used])
    for name in S1._class_dirs(roots["dtd"], S1.DTD_EXCLUDE):
        add("dtd", name, [], files(roots["dtd"], name))
    return items, classes, counts


# ---------------------------------------------------------------- alpha-TIM (GPU)
def lr_readout(Z, b, sp, k):
    """The readout LR chose on validation for a split and k (S1's rule), from a refit file."""
    return best_readout(Z, readouts(b), sp, k, prefix="lr|")


def atim_batches(X, y, shots, Xq, dims, nc, alpha, dev):
    return np.concatenate([atim_predict(np.stack([X[i] for i in ch]), np.stack([y[i] for i in ch]), Xq, dims, nc,
                                        alpha, dev) for ch in chunks(shots, 10)])


def atim_alpha():
    """Choose alpha-TIM's alpha for every backbone x target. It is chosen on the ImageNet-only network at k = ATIM_K and
    LR's readout, with the validation split as the transductive query set."""
    dev = device()
    t0, out = time.time(), {}
    for b, t in pairs():
        y, _, nc, splits = target(t)
        Z, F = np.load(saved("refit", b, t, "imagenet")), np.load(feats(b, t, "imagenet"))
        score = {}
        for a in ATIM_ALPHAS:
            bas = []
            for sp in SPLITS:
                X, dims = readout(F, lr_readout(Z, b, sp, ATIM_K), b)
                val = splits[sp]["val"]
                pred = atim_batches(X, y, splits[sp]["shots"][ATIM_K][:DRAWS], X[val], dims, nc, a, dev)
                bas += [balanced_acc(p, y[val], nc) for p in pred]
            score[a] = float(np.mean(bas))
        out[f"{b}|{t}"] = dict(alpha=max(ATIM_ALPHAS, key=lambda a: score[a]), val_ba=score)
        print(f"alpha-TIM {b} {t}: {out[f'{b}|{t}']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "atim_alpha.json", "w"), indent=1)
    manifest("atim_alpha", seconds=round(time.time() - t0))


def atim(task):
    """alpha-TIM on one task, at the readout LR chose on validation. It is transductive over each split's test set and,
    for DINO ViT-S on HAM10000, separately over the ISIC 2018 test set."""
    dev = device()
    b, t, conds, ext = tasks()[task]
    y, _, nc, splits = target(t)
    alpha = json.load(open(OUT / "atim_alpha.json"))[f"{b}|{t}"]["alpha"]
    t0 = time.time()
    for c in conds:
        if saved("atim", b, t, c).exists():
            continue
        Z, F = np.load(saved("refit", b, t, c)), np.load(feats(b, t, c))
        Fe = np.load(feats(b, "isic", c)) if ext and feats(b, "isic", c).exists() else None
        res = {"alpha": np.array(alpha)}
        for sp in SPLITS:
            for k in KS:
                r = lr_readout(Z, b, sp, k)
                X, dims = readout(F, r, b)
                shots = splits[sp]["shots"][k][:DRAWS]
                res[f"atim|{sp}|{k}|te"] = atim_batches(X, y, shots, X[splits[sp]["te"]], dims, nc, alpha, dev).astype(np.int8)
                if Fe is not None:
                    res[f"atim|{sp}|{k}|ext"] = atim_batches(X, y, shots, readout(Fe, r, b)[0], dims, nc, alpha,
                                                             dev).astype(np.int8)
                res[f"atim|{sp}|{k}|readout"] = np.array(r)
        res.update({f"split|{sp}|te": splits[sp]["te"] for sp in SPLITS})
        save(saved("atim", b, t, c), res)
        print(f"atim {b} {t} {c}: {time.time() - t0:.0f}s", flush=True)
    manifest("atim", task, backbone=b, target=t, alpha=alpha, seconds=round(time.time() - t0))


# ---------------------------------------------------------------- BSCD-FSL episodes (CPU)
def episodes(task):
    from joblib import Parallel, delayed
    b, t, conds = episode_tasks()[task]
    todo = [c for c in conds if not (OUT / "episodes" / b / t / f"{c}.npz").exists()]
    t0, per = time.time(), {}
    for c, shot, r, ab, res in Parallel(n_jobs=cpus(), verbose=2, return_as="generator_unordered")(
            delayed(_episode_job)(b, t, c, s) for c in todo for s in EPISODE_SHOTS):
        per.setdefault(c, dict(readout=np.array(r), ab=np.array(ab, float))).update(res)
        if all(f"lr|k{s}" in per[c] for s in EPISODE_SHOTS):
            save(OUT / "episodes" / b / t / f"{c}.npz", per.pop(c))
            print(f"episodes {b} {t} {c}: done at {time.time() - t0:.0f}s", flush=True)
    manifest("episodes", task, backbone=b, dataset=t, conditions=conds, seconds=round(time.time() - t0))


# ---------------------------------------------------------------- ISIC lesion IDs (a metadata download)
def lesions():
    """ISIC Archive lesion IDs of the ISIC 2018 Task 3 test (collection 67) and training (66) images. Only metadata is
    read, the way confirmatory_test.prepare reads BCN20000's."""
    if os.environ.get("E10_ALLOW_DOWNLOAD") != "1":
        raise SystemExit("lesions downloads ISIC Archive metadata, so it runs only "
                         "with E10_ALLOW_DOWNLOAD=1")
    import urllib.request
    rows = []
    for coll, part in [(67, "test"), (66, "train")]:
        url = ISIC_API.format(coll)
        while url:
            page = json.load(urllib.request.urlopen(url, timeout=60))
            rows += [dict(isic_id=x["isic_id"], lesion_id=x["metadata"].get("clinical", {}).get("lesion_id"), part=part)
                     for x in page["results"]]
            url = page.get("next")
    df = pd.DataFrame(rows)
    LESIONS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LESIONS, index=False)
    print(df.groupby("part").agg(images=("isic_id", "size"), lesions=("lesion_id", "nunique")).to_string(), flush=True)
    manifest("lesions", images=len(df))


# ---------------------------------------------------------------- summary
def correctness(Z, n, b, yte, ye):
    """Per-image correctness, averaged over draws, for each (split, k) on the test split and, where the file has it, the
    ISIC test set. It is taken at the readout with the best mean validation accuracy (S1's rule), or at LR's readout for
    alpha-TIM. Also returns the validation accuracy at that readout."""
    te, ext, val = {}, {}, {}
    for sp in SPLITS:
        for k in KS:
            if n == "atim":
                key, val[sp, k] = f"atim|{sp}|{k}", np.nan
            else:
                r = best_readout(Z, readouts(b), sp, k, prefix=f"{n}|")
                key = f"{n}|{r}|{sp}|{k}"
                val[sp, k] = float(Z[f"{key}|val_ba"].mean())
            te[sp, k] = (Z[f"{key}|te"] == yte[sp][None]).mean(0)
            if f"{key}|ext" in Z:
                ext[sp, k] = (Z[f"{key}|ext"] == ye[None]).mean(0)
    return te, ext, val


def txt(df, index, columns, cell=lambda r: f"{r.gain:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]"):
    if df.empty:
        return "(none)"
    return df.assign(cell=[cell(r) for r in df.itertuples()]).pivot_table(
        index=index, columns=columns, values="cell", aggfunc="first").to_string()


def summarize(into=None):
    """Write the tables, the checks and the verdicts to OUT. A later rerun (such as the one after fetching the ISIC
    lesion IDs) goes into the subfolder `into`, so an earlier summary is never overwritten."""
    t0 = time.time()
    dest = OUT / into if into else OUT
    if not QUICK and (dest / "summary.txt").exists():
        raise SystemExit(f"{dest} already holds a summary. Rerun into a new subfolder with --into.")
    dest.mkdir(parents=True, exist_ok=True)
    info = {t: target(t) for t in sorted({t for _, t in pairs()}, key=TARGETS.index)}
    yte = {t: {sp: v[0][v[3][sp]["te"]] for sp in SPLITS} for t, v in info.items()}
    gte = {t: {sp: pd.factorize(v[1][v[3][sp]["te"]])[0] for sp in SPLITS} for t, v in info.items()}
    ncl = {t: v[2] for t, v in info.items()}
    ye = load_isic("isic_test")[0]["y"].values
    units, unit_text = isic_units()
    TE, EXT, VAL, agree = {}, {}, {}, []
    for b, t, conds, _ in tasks():
        for c in conds:
            for kind in ["refit", "dc", "atim"]:
                if not saved(kind, b, t, c).exists():
                    continue
                Z = np.load(saved(kind, b, t, c))
                agree += [float(Z[key]) for key in Z.files if key.endswith("lr_agree") and not np.isnan(Z[key])]
                for n in (REFIT if kind == "refit" else [kind]):
                    TE[n, b, t, c], ex, VAL[n, b, t, c] = correctness(Z, n, b, yte[t], ye)
                    if ex:
                        EXT[n, b, c] = ex
    clfs = [n for n in INDUCTIVE + ["atim"] if any(key[0] == n for key in TE)]
    kmean = lambda D, key, sp, ks: np.mean([D[key][sp, k] for k in ks], 0)
    boots = {}

    def boot(t, seeds, shared=False):
        key = (t, tuple(seeds or ()), shared)
        if key not in boots:
            boots[key] = (Boot40({sp: ye for sp in SPLITS}, {sp: units for sp in SPLITS}, 7, seeds, shared=True)
                          if t == "isic" else Boot40(yte[t], gte[t], ncl[t], seeds))
        return boots[key]

    def gain_row(B, D, a_keys, b_keys, ks):
        """a minus b, averaged over ks. a_keys and b_keys map a seed (None without seeds) to a key."""
        g, lo, hi, cells = B.gain(lambda s, sp: kmean(D, a_keys(s), sp, ks) - kmean(D, b_keys(s), sp, ks))
        return dict(gain=100 * g, lo=100 * lo, hi=100 * hi, cells_pos=int(sum(x > 0 for x in cells)), cells=len(cells))

    # Table 1 under each classifier
    rows1 = []
    for n in clfs:
        for b, t in pairs():
            if (n, b, t, "imagenet") not in TE:
                continue
            for s in T1_SOURCES:
                sd = [x for x in T1_SEEDS if (n, b, t, f"{s}_s{x}") in TE]
                if sd:
                    rows1.append(dict(classifier=n, backbone=b, target=t, source=s, seeds=len(sd), **gain_row(
                        boot(t, sd), TE, lambda x: (n, b, t, f"{s}_s{x}"), lambda x: (n, b, t, "imagenet"), KS)))
    T1 = pd.DataFrame(rows1)
    # Table 3 under each classifier (ISIC, units shared across shot sets), and LR's intervals under the old bootstrap
    rows3, old = [], []
    for n in clfs:
        if (n, T3_B, "imagenet") not in EXT:
            continue
        for s in T3_SOURCES:
            sd = [x for x in T3_SEEDS if (n, T3_B, f"{s}_s{x}") in EXT]
            if not sd:
                continue
            ak, bk = (lambda x: (n, T3_B, f"{s}_s{x}")), (lambda x: (n, T3_B, "imagenet"))
            rows3.append(dict(classifier=n, source=s, seeds=len(sd), **gain_row(boot("isic", sd), EXT, ak, bk, KS)))
            if n == "lr" and len(sd) > 1 and not QUICK:
                old.append(dict(source=s, **gain_row(boot_ext(len(ye), ye, sd, ALL_SPLITS), EXT, ak, bk, KS)))
    T3 = pd.DataFrame(rows3)

    # classifier against classifier on the ImageNet networks (pooled over the given backbones, which share the splits)
    def cmp(t, a, b_, backbones, ks):
        D = EXT if t == "isic" else TE
        key = (lambda n, bb: (n, bb, "imagenet")) if t == "isic" else (lambda n, bb: (n, bb, t, "imagenet"))
        if not all(key(n, bb) in D for n in (a, b_) for bb in backbones):
            return None
        g, lo, hi, _ = boot(t, None).gain(lambda s, sp: np.mean([kmean(D, key(a, bb), sp, ks) - kmean(D, key(b_, bb), sp, ks)
                                                                 for bb in backbones], 0))
        return dict(gain=100 * g, lo=100 * lo, hi=100 * hi)

    levels = []
    for (n, b, t, c), D in TE.items():
        if c == "imagenet":
            levels += [dict(classifier=n, backbone=b, test=t, k=k, ba=100 * np.mean([boot(t, None).ba(D[sp, k], sp)
                                                                                     for sp in SPLITS])) for k in KS]
    for (n, b, c), D in EXT.items():
        if c == "imagenet":
            levels += [dict(classifier=n, backbone=b, test="isic", k=k, ba=100 * np.mean([boot("isic", None).ba(D[sp, k], sp)
                                                                                         for sp in SPLITS])) for k in KS]
    LV = pd.DataFrame(levels)

    # the default head, chosen on the ImageNet networks' validation accuracy (mean over backbones x targets x k)
    dh = []
    for n in INDUCTIVE:
        v = [np.mean(list(VAL[n, b, t, "imagenet"].values())) for b, t in pairs() if (n, b, t, "imagenet") in VAL]
        if len(v) == len(pairs()):
            dh.append(dict(classifier=n, val_ba=100 * float(np.mean(v))))
    DH = pd.DataFrame(dh)
    head, head_text = "lr", "not decided: some classifier is missing"
    if not DH.empty and "lr" in set(DH.classifier):
        lr_val = DH.set_index("classifier").val_ba["lr"]
        cand = DH[DH.val_ba >= lr_val + 1.0]
        if cand.empty:
            head_text = f"LR stays: no classifier beats its validation accuracy ({lr_val:.1f}%) by 1 point."
        else:
            top = cand.val_ba.max()
            head = min(cand[cand.val_ba >= top - 0.3].classifier, key=SIMPLER.index)
            head_text = (f"{NAMES[head]} becomes the default head: {DH.set_index('classifier').val_ba[head]:.1f}% against "
                         f"LR's {lr_val:.1f}% on validation.")

    # BSCD-FSL episodes
    erows, leak = [], []
    for b, t, conds in episode_tasks():
        for c in conds:
            path = OUT / "episodes" / b / t / f"{c}.npz"
            if path.exists():
                Z = np.load(path)
                erows += [dict(dataset=t, backbone=b, cond=c, family=family(c), classifier=key.split("|k")[0],
                               shot=int(key.split("|k")[1]), acc=100 * Z[key].mean(),
                               ci95=100 * 1.96 * Z[key].std() / np.sqrt(len(Z[key])), readout=str(Z["readout"]))
                          for key in Z.files if "|k" in key]
    EP = pd.DataFrame(erows)
    for t in EPISODE_SETS:
        g = load_target(t)[0]["group"].values
        for shot in EPISODE_SHOTS:
            share = [np.isin(g[q], g[s]).mean() for _, s, q in episodes_of(t, shot)]
            leak.append(dict(dataset=t, shot=shot, queries_sharing_a_group=100 * np.mean(share),
                             episodes_with_any=100 * np.mean([x > 0 for x in share])))

    def episode_gain(t, src, clf="lr", shot=5, b=T3_B):
        d = OUT / "episodes" / b / t
        sd = [x for x in T3_SEEDS if (d / f"{src}_s{x}.npz").exists()]
        if not sd or not (d / "imagenet.npz").exists():
            return None
        base_ = np.load(d / "imagenet.npz")[f"{clf}|k{shot}"]
        A = np.stack([np.load(d / f"{src}_s{x}.npz")[f"{clf}|k{shot}"] - base_ for x in sd])
        rng = np.random.RandomState(0)
        bs = [A[rng.randint(0, len(sd), len(sd))][:, rng.randint(0, A.shape[1], A.shape[1])].mean() for _ in range(N_BOOT)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(gain=100 * A.mean(), lo=100 * lo, hi=100 * hi, seeds=len(sd))

    # the predictions of the plan
    V = []

    def verdict(name, text, holds, value=""):
        V.append(dict(prediction=name, claim=text, holds=holds, value=value))

    def fmt(r):
        return "missing" if r is None else f"{r['gain']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"

    a1 = {bb: (cmp("ham", "lda", "lr", [bb], [5]), cmp("ham", "lda", "lr", [bb], [50])) for bb in ["rn50_dino", "vits_dino"]}
    ok = all(v[0] is not None and v[1] is not None for v in a1.values())
    verdict("A1", "LDA beats LR by >= 1 point at k = 5 (CI above 0) on HAM10000 for both DINO backbones; within 1 point "
            "at k = 50", all(v[0]["gain"] >= 1 and v[0]["lo"] > 0 and abs(v[1]["gain"]) <= 1 for v in a1.values())
            if ok else "not tested", "; ".join(f"{bb}: k=5 {fmt(v[0])}, k=50 {fmt(v[1])}" for bb, v in a1.items()))
    a2 = (cmp("ham", "jsncm", "ncm", S1.BACKBONES, [5]), cmp("ham", "jsncm", "ncm", S1.BACKBONES, [50]))
    verdict("A2", "JS-NCM beats NCM at k = 5 (CI above 0); within 0.3 points at k = 50 (HAM10000, ImageNet networks "
            "of the 4 backbones pooled)", (a2[0]["lo"] > 0 and abs(a2[1]["gain"]) < 0.3) if None not in a2 else
            "not tested", f"k=5 {fmt(a2[0])}, k=50 {fmt(a2[1])}")
    a3 = {t: cmp(t, "dc", "lr", [T3_B] if t == "isic" else S1.BACKBONES, KS) for t in list(info) + ["isic"]}
    verdict("A3", "DC adds no more than +0.5 points over LR on any target (ImageNet networks pooled)",
            all(v["gain"] <= 0.5 for v in a3.values()) if None not in a3.values() else "not tested",
            "; ".join(f"{t}: {fmt(v)}" for t, v in a3.items()))
    a4 = (cmp("ham", "cache", "lr", S1.BACKBONES, [50]), cmp("ham", "cache", "lr", S1.BACKBONES, [5]))
    verdict("A4", "cache + LR beats LR by >= +0.5 at k = 50 and by <= +0.3 at k = 5 (HAM10000, ImageNet networks "
            "pooled)", (a4[0]["gain"] >= 0.5 and a4[1]["gain"] <= 0.3) if None not in a4 else "not tested",
            f"k=50 {fmt(a4[0])}, k=5 {fmt(a4[1])}")
    a5 = cmp("isic", "atim", "lr", [T3_B], [5])
    verdict("A5", "alpha-TIM beats LR by >= +2 points on ISIC at k = 5 (DINO ViT-S, ImageNet only)",
            a5["gain"] >= 2 if a5 else "not tested", fmt(a5))
    g3 = {(r.classifier, r.source): r for r in T3.itertuples()} if not T3.empty else {}
    need = [(n, s) for n in INDUCTIVE for s in ["plant_disease2", "plant", "plant_species", "food"]]
    verdict("T1", "under every non-transductive classifier, the healthy-vs-diseased and 38-class gains on ISIC have CIs "
            "above 0, and species-only and Food-101 stay below +0.5",
            all((g3[n, s].lo > 0) if s in ("plant_disease2", "plant") else (g3[n, s].gain < 0.5) for n, s in need)
            if all(key in g3 for key in need) else "not tested",
            "; ".join(f"{n} {s} {g3[n, s].gain:+.2f}" for n, s in need if (n, s) in g3))
    t2 = [(n, "plant_disease2") for n in ["lr", "lda", "jslda"]]
    verdict("T2", "LDA and JS-LDA keep at most 75% of LR's healthy-vs-diseased gain on ISIC",
            all(g3[n, "plant_disease2"].gain <= 0.75 * g3["lr", "plant_disease2"].gain for n in ["lda", "jslda"])
            if all(key in g3 for key in t2) else "not tested",
            "; ".join(f"{n} {g3[key].gain:+.2f}" for n, key in zip(["lr", "lda", "jslda"], t2) if key in g3))
    t3, t3_ok = [], True
    for n in INDUCTIVE:
        d = T1[T1.classifier == n] if not T1.empty else T1
        if len(d) < len(pairs()) * len(T1_SOURCES):
            t3_ok = False
            continue
        top = d.loc[d.gain.idxmax()]
        t3.append(dict(classifier=n, worst_source_mean=d.groupby("source").gain.mean().max(),
                       largest=f"{top.backbone} {top.target} {top.source}",
                       holds=bool(d.groupby("source").gain.mean().max() <= 0.5 and (top.backbone, top.target, top.source)
                                  == (T3_B, "ham", "plant") and top.lo > 0)))
    verdict("T3", "under every non-transductive classifier, no source gains more than +0.5 averaged over the 12 "
            "backbone-target pairs, and DINO ViT-S + plants on HAM10000 is the largest gain, CI above 0",
            all(r["holds"] for r in t3) if t3_ok else "not tested",
            "; ".join(f"{r['classifier']}: max source mean {r['worst_source_mean']:+.2f}, largest {r['largest']}" for r in t3))
    b1 = (episode_gain("ham", "plant"), episode_gain("cxr", "plant"))
    verdict("B1", "under LR, DINO ViT-S + plants beats ImageNet only on ISIC 5-way 5-shot (CI above 0) and is within "
            "+-0.5 on ChestX", (b1[0]["lo"] > 0 and abs(b1[1]["gain"]) <= 0.5) if None not in b1 else "not tested",
            f"ISIC {fmt(b1[0])}; ChestX {fmt(b1[1])}")
    l1 = pd.DataFrame()
    if old:
        l1 = pd.DataFrame(old).set_index("source")[["gain", "lo", "hi"]].join(
            T3[T3.classifier == "lr"].set_index("source")[["lo", "hi"]], rsuffix="_new")
        l1["ratio"] = (l1.hi_new - l1.lo_new) / (l1.hi - l1.lo)
        sig = l1[l1.lo > 0]
        verdict("L1", "the corrected ISIC intervals are 10-60% wider (median half-width ratio) and the rows significant "
                "now stay significant", bool(1.1 <= l1.ratio.median() <= 1.6 and (sig.lo_new > 0).all()),
                f"median ratio {l1.ratio.median():.2f}; resampling {unit_text}")
    else:
        verdict("L1", "the corrected ISIC intervals are 10-60% wider", "not tested", "")
    if LESIONS.exists():
        m = pd.read_csv(LESIONS).dropna(subset=["lesion_id"])
        both = set(m[m.part == "test"].lesion_id) & set(m[m.part == "train"].lesion_id)
        verdict("L2", "no ISIC 2018 test lesion is also a HAM10000 lesion", len(both) == 0, f"{len(both)} shared")
    else:
        verdict("L2", "no ISIC 2018 test lesion is also a HAM10000 lesion", "not tested", "lesion IDs not fetched")
    VD = pd.DataFrame(V)

    # check LR against the paper's stored predictions and its Table 1
    check = [f"LR reproduces the stored predictions: lowest agreement over files {min(agree):.4f}" if agree else
             "LR reproduction: no stored predictions found"]
    if not QUICK and (OUT_S1 / "gains.csv").exists() and not T1.empty:
        p = pd.read_csv(OUT_S1 / "gains.csv").rename(columns={"a": "source"})
        p = p[(p.b == "imagenet") & (p.readout == "best") & (p.k.astype(str) == "mean")]
        both = T1[T1.classifier == "lr"].merge(p, on=["backbone", "target", "source"], suffixes=("", "_paper"))
        largest = np.abs(both[["gain", "lo", "hi"]].values - both[["gain_paper", "lo_paper", "hi_paper"]].values).max()
        check.append(f"LR's Table 1 against the paper's ({len(both)} cells): largest difference {largest:.4f} points")
    for name, df in [("table1", T1), ("table3", T3), ("levels", LV), ("default_head", DH), ("episodes", EP),
                     ("episode_overlap", pd.DataFrame(leak)), ("isic_intervals", l1.reset_index() if not l1.empty else l1),
                     ("verdict", VD)]:
        df.to_csv(dest / f"{name}.csv", index=False)

    lv = LV.groupby(["classifier", "test", "backbone"]).ba.mean().unstack(["test", "backbone"]) if not LV.empty else LV
    ep = (EP[EP.family.isin(["imagenet", "plant"]) & (EP.backbone == T3_B)].groupby(["dataset", "shot", "classifier", "family"])
          [["acc", "ci95"]].mean().round(2) if not EP.empty else EP)
    L = ["Leaves to Lesions -- better few-shot classifiers on the cached features (tests fixed in "
         "a written plan before any code)." + (" QUICK SMOKE TEST: one split, two draws." if QUICK else "")
         + (f" A rerun into {into}/: the summary in the folder above is the first run's." if into else ""),
         "Exploratory except the predictions in section 7, which were pre-registered (on data seen before).", "",
         "Checks: " + " ".join(check), f"ISIC intervals resample {unit_text}, one resample shared by the five shot sets.", "",
         "1. Accuracy of the ImageNet networks: balanced accuracy (%), mean over k = 5/20/50, test splits (ISIC: DINO ViT-S, "
         "fit on HAM10000 shots):\n", lv.round(1).to_string() if not LV.empty else "(none)", "",
         "2. The default head (validation balanced accuracy of the ImageNet networks, mean over the backbones, targets and "
         "k):\n", DH.round(2).to_string(index=False) if not DH.empty else "(none)", head_text, "",
         "3. Table 1 under each classifier: gain over ImageNet (points, best readout per classifier, mean over k, 95% CI over "
         "seeds, splits and test groups):\n", txt(T1, ["backbone", "target", "source"], "classifier"), "",
         "4. Table 3 under each classifier: DINO ViT-S on the ISIC 2018 test set, gain over ImageNet (points, mean over k):\n",
         txt(T3, "source", "classifier"), "",
         "5. LR's ISIC intervals, the paper's bootstrap (each shot set resampled separately) against the corrected one:\n",
         l1.round(2).to_string() if not l1.empty else "(not computed)", "",
         f"6. BSCD-FSL episodes ({N_WAY}-way, {N_QUERY} queries, {N_EPISODES} episodes): DINO ViT-S, ImageNet only and "
         "plants (mean over seeds), accuracy % with 1.96 SD / sqrt(episodes):\n", ep.to_string() if not EP.empty else "(none)",
         "Queries sharing a lesion (ISIC) or patient (ChestX) with a support image:\n",
         pd.DataFrame(leak).round(2).to_string(index=False), "",
         "7. Predictions (pre-registered):\n", VD.to_string(index=False)]
    text = "\n".join(L)
    (dest / "summary.txt").write_text(text)
    print(text)
    manifest("summarize", dest=dest, seconds=round(time.time() - t0))


# ---------------------------------------------------------------- self-test
def selftest():
    """Quick checks on small synthetic arrays (seconds, no data files). They compare LR with fit_predict, LDA with
    sklearn's and Boot40 with the paper's bootstrap, and check the James-Stein factors, the cache term at a = 0, the
    calibrated covariance and alpha-TIM's output shapes."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    rng, nc = np.random.RandomState(0), 7

    def data(n_per, d, sep=2.0):
        y = np.repeat(np.arange(nc), n_per)
        return (rng.randn(len(y), d) + sep * rng.randn(nc, d)[y]).astype(np.float32), y

    def shots(y, k):
        return np.concatenate([np.flatnonzero(y == c)[:k] for c in range(nc)])

    X, y = data(60, 48)
    idx = shots(y, 5)
    ev = np.setdiff1d(np.arange(len(y)), idx)
    for dims in (None, [16, 32]):
        assert (fit_predict(X, y, idx, [ev], dims)[0] == inductive(X[idx], y[idx], [X[ev]], nc, 5, dims)["lr"][0]).all()
    o = inductive(X[idx], y[idx], [X[ev]], nc, 5, None, ab=(0.0, 1.0))
    assert (o["cache"][0] == o["lr"][0]).all(), "cache at a = 0 must equal LR"
    for k, d in [(5, 40), (50, 30), (20, 300)]:
        X, y = data(k + 40, d)
        idx = shots(y, k)
        ev = np.setdiff1d(np.arange(len(y)), idx)
        f = prep(X[idx], None)
        Zs, Ze = np.asarray(f(X[idx]), np.float64), np.asarray(f(X[ev]), np.float64)
        sk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Zs, y[idx])
        coef, icpt = lda_solver(Zs, y[idx], nc)(sk.means_)
        assert np.allclose(coef, sk.coef_, rtol=1e-6, atol=1e-9 * np.abs(sk.coef_).max()), ("LDA coef", k, d)
        assert np.allclose(icpt, sk.intercept_, rtol=1e-6, atol=1e-9 * np.abs(sk.intercept_).max()), ("LDA icpt", k, d)
        assert (inductive(X[idx], y[idx], [X[ev]], nc, k, None)["lda"][0] == sk.predict(Ze)).all(), ("LDA pred", k, d)
    X, y = data(5, 64, sep=20.0)
    assert js_means(X.astype(np.float64), y, nc, 5)[1].mean() < 0.05, "well-separated classes should barely shrink"
    X, y = data(5, 64, sep=0.0)
    assert js_means(X.astype(np.float64), y, nc, 5)[1].mean() > 0.4, "classes without signal should shrink a lot"
    base_ = DCBase.__new__(DCBase)
    base_.means = np.array([[0.0] * 4, [3.0] * 4, [-9.0] * 4])
    base_.roots = [0.3 * rng.randn(30, 4) for _ in range(3)]
    S = dc_draw(base_, np.zeros(4), 200000, np.random.default_rng(0))
    want = (base_.roots[0].T @ base_.roots[0] + base_.roots[1].T @ base_.roots[1]) / 2 + DC_ALPHA
    assert np.isfinite(S).all() and np.abs(np.cov(S.T) - want).max() < 0.06 and np.abs(S.mean(0) - 1.0).max() < 0.02, \
        "calibrated distribution"
    ns_img = 90
    yte = {sp: rng.randint(0, 3, ns_img) for sp in ALL_SPLITS}
    gidx = {sp: pd.factorize(rng.randint(0, 60, ns_img))[0] for sp in ALL_SPLITS}
    cb = {(t, sp): rng.rand(ns_img) for t in [0, 1, 2] for sp in ALL_SPLITS}
    shared = rng.rand(ns_img)
    diff = lambda t, sp: cb[t, sp] - shared
    assert Boot(yte, gidx, 3, [0, 1, 2]).gain(diff)[:3] == Boot40(yte, gidx, 3, [0, 1, 2]).gain(diff)[:3]
    one = {sp: yte[0] for sp in ALL_SPLITS}
    same = {sp: gidx[0] for sp in ALL_SPLITS}
    w_ind = Boot40(one, same, 3, None).gain(lambda t, sp: shared - 0.5)
    w_sh = Boot40(one, same, 3, None, shared=True).gain(lambda t, sp: shared - 0.5)
    assert w_sh[2] - w_sh[1] > 1.5 * (w_ind[2] - w_ind[1]), "a shared test set must give a wider interval"
    X, y = data(30, 16)
    idx = shots(y, 5)
    ev = np.setdiff1d(np.arange(len(y)), idx)
    pred = atim_predict(np.stack([X[idx]] * 2), np.stack([y[idx]] * 2), X[ev], None, nc, 5.0, torch.device("cpu"), 20)
    assert pred.shape == (2, len(ev)) and 0 <= pred.min() and pred.max() < nc
    print("selftest passed (LR, LDA at 3 sizes, James-Stein factors, cache term at a = 0, calibrated covariance, "
          "Boot40 against the paper's bootstrap and on a shared test set, alpha-TIM)", flush=True)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
def network(b, c):
    """Backbone b under condition c, one of the paper's networks (checkpoints in the screen's folder)."""
    return build(b, c, OUT_S1 / b / "ckpt", S1.SOURCES)


def base_cache():
    t0 = time.time()
    items, classes, counts = base_items()
    d = OUT / "cache"
    d.mkdir(parents=True, exist_ok=True)
    _D.cache_images(items, d / "dc_base_u8.npy", 256)
    pd.DataFrame(dict(y=[y for _, y in items])).to_csv(d / "dc_base_index.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "dc_base_classes.csv", index=False)
    print(f"base set: {len(items)} images in {len(classes)} classes, of which "
          f"{sum(c['unused'] < DC_BASE_N for c in counts)} include images a run trained on", flush=True)
    manifest("base_cache", classes=len(classes), images=len(items), seconds=round(time.time() - t0))


def base(task):
    """Base-image features of every network of one backbone (common.features.extract, into classifiers)."""
    b = S1.BACKBONES[task]
    t0 = time.time()
    images = np.load(OUT / "cache" / "dc_base_u8.npy", mmap_mode="r")
    yb = pd.read_csv(OUT / "cache" / "dc_base_index.csv")["y"].values
    _F.extract(b, f"base {b}", networks(b), pd.DataFrame(dict(y=yb)), images, OUT / b / "dc_base", network)
    manifest("base", task, backbone=b, seconds=round(time.time() - t0))


def episodes_of(t, shot):
    return _EP.episodes_of(t, shot, N_EPISODES)


def episode_readout(b, t, c):
    return _EP.episode_readout(OUT_S1 / b / t / f"preds_{c}.npz", b, SPLITS)


def _episode_job(b, t, c, shot):
    """common.episodes.episode_job for one network and shot count (a worker process)."""
    return _EP.episode_job(b, t, c, shot, feats(b, t, c), OUT_S1 / b / t / f"preds_{c}.npz", saved("refit", b, t, c),
                           OUT / b / "dc_base" / f"feats_{c}.npz", SPLITS, N_EPISODES)


def isic_units():
    return _isic_units(LESIONS)


class Boot40(_BS.Boot):
    """The paper's hierarchical bootstrap with two additions. With shared=True, every split scores the same test set
    (ISIC), so one resample of its units serves all splits. With seeds=None, a comparison without training seeds
    (ImageNet networks) resamples only splits and test units. A single seed or split is not inflated by
    sqrt(n/(n-1))."""
    def __init__(self, yte, gidx, nc, seeds=None, shared=False):
        super().__init__(yte, gidx, nc, seeds or None, n_boot=N_BOOT, shared=shared, guard=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["selftest", "refit", "base_cache", "base", "dc", "atim_alpha", "atim", "episodes",
                                     "lesions", "summarize", "tasks"])
    ap.add_argument("--task", type=int)
    ap.add_argument("--into", help="summarize: write into this new subfolder of the output folder")
    a = ap.parse_args()
    if a.step == "tasks":
        print(len(tasks()), len(episode_tasks()))
    elif a.step in ("refit", "dc"):
        run_task(a.step, {"refit": _refit_job, "dc": _dc_job}[a.step], a.task)
    elif a.step in ("base", "atim", "episodes"):
        {"base": base, "atim": atim, "episodes": episodes}[a.step](a.task)
    elif a.step == "summarize":
        summarize(a.into)
    else:
        {"selftest": selftest, "base_cache": base_cache, "atim_alpha": atim_alpha, "lesions": lesions}[a.step]()
