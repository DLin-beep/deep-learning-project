"""Can combining the PlantVillage network with the ImageNet-only one keep only what helps (stage 9)?

The one transfer that holds up (frozen DINO ViT-S trained on PlantVillage, few-shot HAM10000) is combined with the
ImageNet-only network in three ways. Each way decides how much of the source network to keep from the validation
split only. The result is then scored on the HAM10000 test lesions and on the held-out ISIC 2018 test set.
  fusion     both networks' features side by side
             - fixed: the CLS token of each network, no choice
             - select: the classifier input is chosen on validation among either network alone (5 readouts each)
               and every pair of one readout per network (b9, b12, CLS, b6+b9+b12)
             - sparse: L1 logistic regression (one-vs-rest) on all block features of both networks (b6+b9+b12 of
               each), its strength chosen on validation, so it keeps individual features (the L1 idea of
               first_pilot.py)
  blend      weight-space interpolation theta = (1 - a) ImageNet + a source, a in {0, 0.25, 0.5, 0.75, 1}, chosen
             with the readout on validation. Blocks 1-6 are shared, so only blocks 7-12 and the final norm move.
  ensemble   the two networks' classifiers (each at its validation-chosen readout) averaged with weight w in
             {0, 0.25, 0.5, 0.75, 1} on the source, w chosen on validation
The sources are PlantVillage (38 species x disease classes), PlantVillage with healthy-vs-diseased labels, and
Food-101 as the control, since in the ResNet pilot fusion "helped" Food-101 as much as PlantVillage. Each has 6
seeds. Splits, shots (k = 5/20/50 x 20 draws) and logistic regression are the screen's (stage 1, source_screen.py),
and the hierarchical bootstrap is that of the credibility checks (stage 4, credibility_checks.py). Everything is fixed
before any test score of this experiment is seen.

Steps:
  blend_extract          features of the blended networks on HAM10000 and the ISIC 2018 test set (GPU)
  evaluate --task i      every method for one source (CPU; i in 0-2)
  summarize              -> outputs/keep_what_helps/summary.txt (CPU)
"""
import argparse
import itertools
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
import credibility_checks as S4  # noqa: E402
from common.heads import lr_fit as _lr_fit, standardizer as _standardizer  # noqa: E402

OUT = P.ROOT / "outputs" / "keep_what_helps"
B = "vits_dino"
SOURCES9 = ["plant", "plant_disease2", "food"]
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
ALPHAS = [0.25, 0.5, 0.75]                  # blends; 0 = ImageNet only, 1 = the source network
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]       # ensemble weight on the source network
FUSE = ["b9", "b12", "cls", "cat"]          # b6 is identical in both networks (blocks 1-6 are frozen)
L1_CS = [0.2, 1.0, 5.0, 25.0]            # L1 strengths for the sparse fusion (liblinear, one-vs-rest)


def blend_name(a, s, t):
    return f"blend{int(round(100 * a)):02d}_{s}_s{t}"


def feats_path(t, c):
    """HAM10000 or ISIC test features of a condition. Blends live in this experiment's folder, OUT."""
    if c.startswith("blend"):
        return OUT / "feats" / t / f"feats_{c}.npz"
    return (S1.OUT / B / "ham" if t == "ham" else S4.OUT / B / "isic_test") / f"feats_{c}.npz"


# ---------------------------------------------------------------- blended networks
@torch.no_grad()
def blend_extract():
    dev = P.device()
    base = S1.imagenet_model(B).state_dict()
    mean, std = S1.norm_stats(B)
    mean = torch.tensor(mean).view(1, 3, 1, 1).to(dev); std = torch.tensor(std).view(1, 3, 1, 1).to(dev)
    data = {"ham": S1.load_target("ham"), "isic_test": S4.load_isic("isic_test")}
    for s, t in itertools.product(SOURCES9, SEEDS):
        names = {a: blend_name(a, s, t) for a in ALPHAS}
        if all(feats_path(d, n).exists() for d in data for n in names.values()):
            continue
        sd = torch.load(S1.OUT / B / "ckpt" / f"{s}_s{t}.pt", map_location="cpu")
        for a, name in names.items():
            t0 = time.time()
            m = S1.imagenet_model(B)
            m.load_state_dict({k: (1 - a) * v + a * sd[k] if k in sd else v for k, v in base.items()})
            m = m.eval().to(dev)
            for d, (tab, images) in data.items():
                path = feats_path(d, name)
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                feats = {}
                for i in range(0, len(tab), 256):
                    x = torch.from_numpy(np.array(images[i:i + 256])).to(dev).float().div_(255)
                    for k, v in S1.stage_features(B, m, (x - mean) / std).items():
                        feats.setdefault(k, []).append(v.cpu().numpy().astype(np.float16))
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, **{k: np.concatenate(v) for k, v in feats.items()}, y=tab["y"].values)
                os.replace(tmp, path)
            print(f"{name}: {time.time() - t0:.0f}s", flush=True)
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()


# ---------------------------------------------------------------- classifiers (run in worker processes)
def _eval_inputs(Xh, Xi, key, splits, y, ks, dims, out, l1_c=None, src_cols=None):
    """The screen's protocol for one classifier input.

    For each split, k and draw, fit on the shots and predict the validation images, the HAM10000 test images and the
    ISIC 2018 test images."""
    for sp, split in splits.items():
        for k in ks:
            val_ba, te, isic, kept = [], [], [], []
            for idx in split["shots"][k]:
                z = _standardise(Xh, idx, dims)
                clf = _fit(z(Xh[idx]), y[idx], l1_c)
                val_ba.append(Q.balanced_acc(clf.predict(z(Xh[split["val"]])), y[split["val"]], 7))
                te.append(clf.predict(z(Xh[split["te"]])).astype(np.int8))
                isic.append(clf.predict(z(Xi)).astype(np.int8))
                if src_cols is not None:          # share of the kept (non-zero) features that come from the source
                    nz = np.abs(clf.coef_).sum(0) > 0
                    kept.append([nz.sum(), nz[src_cols].sum()])
            out[f"{key}|{sp}|{k}|val_ba"] = np.array(val_ba)
            out[f"{key}|{sp}|{k}|test_pred"] = np.stack(te)
            out[f"{key}|{sp}|{k}|isic_pred"] = np.stack(isic)
            if src_cols is not None:
                out[f"{key}|{sp}|{k}|kept"] = np.array(kept)


def _single_job(hpath, ipath, r, splits, y, ks):
    import warnings
    warnings.filterwarnings("ignore")
    Fh, Fi = np.load(hpath), np.load(ipath)
    (Xh, dims), (Xi, _) = S1.readout(Fh, r, B), S1.readout(Fi, r, B)
    out = {}
    _eval_inputs(Xh, Xi, r, splits, y, ks, dims, out)
    return out


def _fuse_job(paths_in, paths_src, r_in, r_src, splits, y, ks):
    import warnings
    warnings.filterwarnings("ignore")
    (Hin, Iin), (Hsrc, Isrc) = [(np.load(h), np.load(i)) for h, i in (paths_in, paths_src)]
    Xa, _ = S1.readout(Hin, r_in, B); Xb, _ = S1.readout(Hsrc, r_src, B)
    Ia, _ = S1.readout(Iin, r_in, B); Ib, _ = S1.readout(Isrc, r_src, B)
    out = {}
    _eval_inputs(np.hstack([Xa, Xb]), np.hstack([Ia, Ib]), f"{r_in}+{r_src}", splits, y, ks,
                 [Xa.shape[1], Xb.shape[1]], out)       # equal total weight per network
    return out


def _sparse_job(paths_in, paths_src, c, splits, y, ks):
    import warnings
    warnings.filterwarnings("ignore")
    (Hin, Iin), (Hsrc, Isrc) = [(np.load(h), np.load(i)) for h, i in (paths_in, paths_src)]
    Xa, _ = S1.readout(Hin, "cat", B); Xb, _ = S1.readout(Hsrc, "cat", B)
    Ia, _ = S1.readout(Iin, "cat", B); Ib, _ = S1.readout(Isrc, "cat", B)
    src_cols = np.arange(Xa.shape[1], Xa.shape[1] + Xb.shape[1])
    out = {}
    _eval_inputs(np.hstack([Xa, Xb]), np.hstack([Ia, Ib]), f"l1_{c:g}", splits, y, ks, None, out, l1_c=c,
                 src_cols=src_cols)
    return out


def _ens_job(paths_in, paths_src, r_in, r_src, splits, y, ks):
    """Mix the probabilities of both classifiers with each weight in WEIGHTS.

    r_in and r_src map (split, k) to the readout chosen on validation."""
    import warnings
    warnings.filterwarnings("ignore")
    (Hin, Iin), (Hsrc, Isrc) = [(np.load(h), np.load(i)) for h, i in (paths_in, paths_src)]
    out = {}
    for sp, split in splits.items():
        for k in ks:
            probs = []
            for (H, I), r in [((Hin, Iin), r_in[sp, k]), ((Hsrc, Isrc), r_src[sp, k])]:
                (Xh, dims), (Xi, _) = S1.readout(H, r, B), S1.readout(I, r, B)
                p = []
                for idx in split["shots"][k]:
                    z = _standardise(Xh, idx, dims)
                    clf = _fit(z(Xh[idx]), y[idx])
                    p.append([clf.predict_proba(z(A)) for A in (Xh[split["val"]], Xh[split["te"]], Xi)])
                probs.append(p)
            for w in WEIGHTS:
                key = f"w{int(round(100 * w)):03d}"
                mix = [[(1 - w) * a + w * b for a, b in zip(pa, pb)] for pa, pb in zip(*probs)]
                out[f"{key}|{sp}|{k}|val_ba"] = np.array([Q.balanced_acc(m[0].argmax(1), y[split["val"]], 7) for m in mix])
                out[f"{key}|{sp}|{k}|test_pred"] = np.stack([m[1].argmax(1) for m in mix]).astype(np.int8)
                out[f"{key}|{sp}|{k}|isic_pred"] = np.stack([m[2].argmax(1) for m in mix]).astype(np.int8)
    return out


# ---------------------------------------------------------------- evaluation
def _save(path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, path)


def _run(jobs, n_per_key, fn):
    """Run jobs (key, delayed call) in parallel; save each key's file as soon as all its jobs are done."""
    from joblib import Parallel
    per, need = {}, dict(n_per_key)
    keys = [k for k, _ in jobs]
    for key, res in zip(keys, Parallel(n_jobs=S1.cpus(), verbose=2, return_as="generator")(c for _, c in jobs)):
        per.setdefault(key, {}).update(res)
        need[key] -= 1
        if need[key] == 0:
            _save(fn(key), per.pop(key))


def chosen(S, sp, k, rs):
    return max(rs, key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())


def evaluate(s):
    from joblib import delayed
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    rs = S1.readouts(B)
    single = lambda c: OUT / "preds" / f"single_{c}.npz"
    paths = lambda c: (feats_path("ham", c), feats_path("isic_test", c))
    # 1. every network alone, at every readout: ImageNet, the source runs and their blends
    conds = ["imagenet"] + [f"{s}_s{t}" for t in SEEDS] + [blend_name(a, s, t) for t in SEEDS for a in ALPHAS]
    todo = [c for c in conds if not single(c).exists()]
    print(f"{s}: single networks for {len(todo)} conditions", flush=True)
    _run([(c, delayed(_single_job)(*paths(c), r, splits, y, S1.KS)) for c in todo for r in rs],
         {c: len(rs) for c in todo}, single)
    # 2. fusion (one readout of each network side by side) and the sparse classifier on all block features
    fuse = lambda t: OUT / "preds" / f"fuse_{s}_s{t}.npz"
    todo = [t for t in SEEDS if not fuse(t).exists()]
    pairs = list(itertools.product(FUSE, FUSE))
    jobs = [(t, delayed(_fuse_job)(paths("imagenet"), paths(f"{s}_s{t}"), a, b, splits, y, S1.KS)) for t in todo
            for a, b in pairs]
    jobs += [(t, delayed(_sparse_job)(paths("imagenet"), paths(f"{s}_s{t}"), c, splits, y, S1.KS)) for t in todo
             for c in L1_CS]
    print(f"{s}: fusion for seeds {todo}", flush=True)
    _run(jobs, {t: len(pairs) + len(L1_CS) for t in todo}, fuse)
    # 3. ensemble of the two classifiers at their validation-chosen readouts
    ens = lambda t: OUT / "preds" / f"ens_{s}_s{t}.npz"
    todo = [t for t in SEEDS if not ens(t).exists()]
    S_in = np.load(single("imagenet"))
    r_in = {(sp, k): chosen(S_in, sp, k, rs) for sp in S1.SPLITS for k in S1.KS}
    jobs = []
    for t in todo:
        S_src = np.load(single(f"{s}_s{t}"))
        r_src = {(sp, k): chosen(S_src, sp, k, rs) for sp in S1.SPLITS for k in S1.KS}
        jobs.append((t, delayed(_ens_job)(paths("imagenet"), paths(f"{s}_s{t}"), r_in, r_src, splits, y, S1.KS)))
    print(f"{s}: ensembles for seeds {todo}", flush=True)
    _run(jobs, {t: 1 for t in todo}, ens)


# ---------------------------------------------------------------- summary
METHODS = ["source alone", "fusion: CLS + CLS", "fusion: chosen input", "fusion: sparse (L1)", "blend", "ensemble"]


def summarize():
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    te = {sp: splits[sp]["te"] for sp in S1.SPLITS}
    yte = {sp: y[te[sp]] for sp in S1.SPLITS}
    Bh = S4.BootS(yte, {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}, 7, SEEDS)
    ye = S4.load_isic("isic_test")[0]["y"].values
    Be = S4._boot_ext(len(ye), ye, SEEDS)
    rs = S1.readouts(B)
    load = lambda name: np.load(OUT / "preds" / f"{name}.npz")
    S_in = load("single_imagenet")
    # check that the single-network predictions reproduce the screen's
    st1 = np.load(S1.OUT / B / "ham" / "preds_imagenet.npz")
    same = np.mean([(S_in[f"{r}|{sp}|{k}|test_pred"] == st1[f"{r}|{sp}|{k}|test_pred"]).mean()
                    for r in rs for sp in S1.SPLITS for k in S1.KS])
    rows, picks = [], []

    def correct(src, key, sp, k):
        """(HAM10000 test, ISIC test) per-image accuracy over the draws for one stored classifier input."""
        return ((src[f"{key}|{sp}|{k}|test_pred"] == yte[sp][None]).mean(0),
                (src[f"{key}|{sp}|{k}|isic_pred"] == ye[None]).mean(0))

    def best(cands, sp, k):
        """The candidate (label, stored file, key) with the highest mean validation accuracy."""
        return max(cands, key=lambda c: c[1][f"{c[2]}|{sp}|{k}|val_ba"].mean())

    imagenet = {(sp, k): correct(S_in, chosen(S_in, sp, k, rs), sp, k) for sp in S1.SPLITS for k in S1.KS}
    for s in SOURCES9:
        S_src = {t: load(f"single_{s}_s{t}") for t in SEEDS}
        S_bl = {(a, t): load(f"single_{blend_name(a, s, t)}") for a in ALPHAS for t in SEEDS}
        F = {t: load(f"fuse_{s}_s{t}") for t in SEEDS}
        E = {t: load(f"ens_{s}_s{t}") for t in SEEDS}
        M = {}
        for t, sp, k in itertools.product(SEEDS, S1.SPLITS, S1.KS):
            alone = [("source", S_src[t], r) for r in rs]
            fused = [(f"{a}+{b}", F[t], f"{a}+{b}") for a, b in itertools.product(FUSE, FUSE)]
            sel = best([("imagenet", S_in, r) for r in rs] + alone + fused, sp, k)
            l1 = best([(f"l1_{c:g}", F[t], f"l1_{c:g}") for c in L1_CS], sp, k)
            bl = best([("a=0", S_in, r) for r in rs] + [(f"a={a:g}", S_bl[a, t], r) for a in ALPHAS for r in rs]
                      + [("a=1", S_src[t], r) for r in rs], sp, k)
            en = best([(f"w={w:g}", E[t], f"w{int(round(100 * w)):03d}") for w in WEIGHTS], sp, k)
            choice = {"source alone": best(alone, sp, k), "fusion: CLS + CLS": ("cls+cls", F[t], "cls+cls"),
                      "fusion: chosen input": sel, "fusion: sparse (L1)": l1, "blend": bl, "ensemble": en}
            for m, (label, src, key) in choice.items():
                M[m, t, sp, k] = correct(src, key, sp, k)
                picks.append(dict(source=s, method=m, seed=t, split=sp, k=k, picked=label))
            kept = F[t][f"{l1[2]}|{sp}|{k}|kept"]
            picks.append(dict(source=s, method="sparse: share of kept features from the source", seed=t, split=sp, k=k,
                              picked=f"{kept[:, 1].sum() / max(kept[:, 0].sum(), 1):.2f}"))
        for m in METHODS:
            for test, idx, Bx in [("HAM10000", 0, Bh), ("ISIC 2018 test", 1, Be)]:
                for ref in ["imagenet", "source alone"]:
                    if ref == m:
                        continue
                    base = (lambda t, sp, k: imagenet[sp, k][idx]) if ref == "imagenet" else \
                        (lambda t, sp, k: M["source alone", t, sp, k][idx])
                    gg, lo, hi, cells = Bx.gain(lambda t, sp: np.mean([M[m, t, sp, k][idx] - base(t, sp, k)
                                                                      for k in S1.KS], 0))
                    rows.append(dict(source=s, method=m, test=test, vs=ref, gain=100 * gg, lo=100 * lo, hi=100 * hi,
                                     cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
        print("summarized", s, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df, pk = pd.DataFrame(rows), pd.DataFrame(picks)
    df.to_csv(OUT / "keep_what_helps.csv", index=False); pk.to_csv(OUT / "choices.csv", index=False)
    df = df.assign(txt=[f"{r.gain:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] {r.cells_pos}" for r in df.itertuples()])
    L = ["Leaves to Lesions -- stage 9: keep only what helps (DINO ViT-S; seeds "
         f"{SEEDS}; HAM10000 shots, k = 5/20/50 x 20 draws; every choice made on the validation split).",
         f"Check: single-network predictions reproduce stage 1's for {100 * same:.2f}% of test images.", "",
         "Gain over the ImageNet-only network (points, mean over k, 95% CI, cells positive):\n"]
    for ref in ["imagenet", "source alone"]:
        if ref == "source alone":
            L.append("\nGain over the source network alone (does combining add anything?):\n")
        x = df[df.vs == ref]
        L.append(x.pivot_table(index=["source", "method"], columns="test", values="txt", aggfunc="first")
                 .reindex([(s, m) for s in SOURCES9 for m in METHODS if not (ref == m)]).dropna(how="all").to_string())
    L.append("\nWhat the validation split chose (share of seed x split x k cells):\n")
    for m in ["blend", "ensemble", "fusion: chosen input", "fusion: sparse (L1)"]:
        c = pk[pk.method == m]
        lab = c.picked if m != "fusion: chosen input" else c.picked.map(
            lambda p: "ImageNet only" if p == "imagenet" else ("source only" if p == "source" else "both"))
        L.append(f"{m}:\n" + (pd.crosstab(c.source, lab, normalize="index") * 100).round(0).to_string() + "\n")
    kp = pk[pk.method.str.startswith("sparse: share")]
    L.append("Sparse classifier, share of its kept features that come from the source network (mean):\n"
             + kp.assign(v=kp.picked.astype(float)).groupby("source").v.mean().round(2).to_string())
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
def _standardise(Xh, idx, dims):
    return _standardizer(Xh[idx], dims)


def _fit(Z, y, l1_c=None):
    from sklearn.linear_model import LogisticRegression
    if l1_c is None:
        return _lr_fit(Z, y)
    return LogisticRegression(penalty="l1", C=l1_c, solver="liblinear").fit(Z, y)   # saga stalls at n << p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["blend_extract", "evaluate", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "blend_extract":
        blend_extract()
    elif a.step == "evaluate":
        evaluate(SOURCES9[a.task])
    else:
        summarize()
