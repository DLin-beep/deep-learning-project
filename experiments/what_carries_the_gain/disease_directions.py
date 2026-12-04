"""Does the PlantVillage transfer live in a few disease-detecting directions?

The tests were fixed before any run. For each
healthy-vs-diseased PlantVillage network (plant_disease2, 6 seeds), directions in its CLS features are found on about
2,200 plant images it never trained on:
  disease  linear discriminants of the 38 classes after removing each species' mean
  species  linear discriminants of the 14 species
  random   random orthonormal directions (control)

The skin test is the usual frozen few-shot evaluation (CLS readout, k = 5/20/50, 5 splits x 20 draws, HAM10000 and
the ISIC 2018 test set). Its features are the ImageNet-only CLS features plus the plant features along only those
directions (each block weighted equally, as for the 'cat' readout), or the plant features with the directions removed.

Usage, from the project root (writes outputs/disease_directions/disease_dirs.txt):
  python -I experiments/what_carries_the_gain/disease_directions.py extract    (GPU)
  python -I experiments/what_carries_the_gain/disease_directions.py evaluate   (CPU)
"""
import argparse
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P        # noqa: E402
import source_screen as S1      # noqa: E402
import credibility_checks as S4      # noqa: E402
import abnormality_sources as S11    # noqa: E402
from common.heads import lr_fit as _lr_fit, standardizer as _standardizer  # noqa: E402

OUT = P.ROOT / "outputs" / "disease_directions"
B, SOURCE = "vits_dino", "plant_disease2"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
PER_CLASS = 60                                  # plant images per class for finding the directions
ADD = [(kind, d) for kind in ["disease", "species", "random"] for d in (4, 12)]
CONDS = ["plant"] + [f"add_{kind}{d}" for kind, d in ADD] + ["drop_disease12", "drop_random12"]
NAMES = {"plant": "plant network (all 384 features)", "drop_disease12": "plant minus 12 disease directions",
         "drop_random12": "plant minus 12 random directions",
         **{f"add_{kind}{d}": f"ImageNet + {d} {kind} directions" for kind, d in ADD}}


def plant_images(seed):
    """Up to PER_CLASS images of each of the 38 PlantVillage classes that this seed's network never trained on."""
    root = S1.DATA / "plantvillage" / "repo" / "raw" / "segmented"
    used = {f for f, _ in S1.source_items(SOURCE, random.Random(seed))[0]}
    rng, items = random.Random(500 + seed), []
    for c, name in enumerate(S1._class_dirs(root)):
        files = [str(p) for p in sorted((root / name).iterdir()) if p.suffix.lower() in S1.IMG_EXTS and str(p) not in used]
        items += [(f, c) for f in rng.sample(files, min(PER_CLASS, len(files)))]
    return items, S1._class_dirs(root)


@torch.no_grad()
def extract():
    dev = P.device()
    (OUT / "plant_feats").mkdir(parents=True, exist_ok=True)
    for t in SEEDS:
        path = OUT / "plant_feats" / f"{SOURCE}_s{t}.npz"
        if path.exists():
            continue
        items, classes = plant_images(t)
        m = S1.build(B, f"{SOURCE}_s{t}").eval().to(dev)
        dl = torch.utils.data.DataLoader(P.ImageList(items, P.EVAL_TF), batch_size=128, num_workers=min(6, S1.cpus()))
        X = np.concatenate([m.forward_features(x.to(dev))[:, 0].float().cpu().numpy() for x, _ in dl])
        np.savez(path, X=X, y=np.array([c for _, c in items]), classes=np.array(classes))
        print(f"{SOURCE}_s{t}: {len(items)} plant images", flush=True)
        del m


def directions(t, kind, d):
    """An orthonormal basis (384 x d) of seed t's disease, species or random directions."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    F = np.load(OUT / "plant_feats" / f"{SOURCE}_s{t}.npz")
    X, y, classes = F["X"].astype(np.float64), F["y"], F["classes"]
    species = pd.factorize(np.array([classes[c].split("___")[0] for c in y]))[0]
    if kind == "random":
        W = np.random.RandomState(100 + t).randn(X.shape[1], d)
    elif kind == "species":
        W = LDA(solver="eigen", shrinkage="auto").fit(X, species).scalings_[:, :d]
    else:
        means = pd.DataFrame(X).groupby(species).transform("mean").values
        W = LDA(solver="eigen", shrinkage="auto").fit(X - means, y).scalings_[:, :d]
    return np.linalg.qr(W)[0]


def features(cond, t, target):
    """(features, block sizes) for one condition and seed on 'ham' or 'isic_test'."""
    path = lambda c: (S1.OUT / B / "ham" if target == "ham" else S4.OUT / B / "isic_test") / f"feats_{c}.npz"
    I = np.load(path("imagenet"))["cls"].astype(np.float64)
    if cond == "imagenet":
        return I, None
    Pf = np.load(path(f"{SOURCE}_s{t}"))["cls"].astype(np.float64)
    if cond == "plant":
        return Pf, None
    how, kind, d = re.fullmatch(r"(add|drop)_([a-z]+)(\d+)", cond).groups()   # "add_disease12" -> add, disease, 12
    d = int(d)
    Q = directions(t, kind, d)
    if how == "add":
        return np.hstack([I, Pf @ Q]), [I.shape[1], d]
    return Pf - (Pf @ Q) @ Q.T, None


def evaluate():
    from joblib import Parallel, delayed
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    jobs = [("imagenet", SEEDS[0])] + [(c, t) for c in CONDS for t in SEEDS]
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(delayed(_run)(c, t, y, splits, ye) for c, t in jobs)
    ham = {S11._name(c, t): h for c, t, h, _ in out}
    isic = {S11._name(c, t): e for c, t, _, e in out}
    Bh = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7, SEEDS)
    Be = S4._boot_ext(len(ye), ye, SEEDS)
    tests = {"HAM10000": (ham, Bh), "ISIC 2018 test": (isic, Be)}
    comps = [(c, "imagenet") for c in CONDS] + [
        ("add_disease12", "add_random12"), ("add_disease12", "add_species12"), ("add_disease4", "add_random4"),
        ("add_disease4", "add_species4"), ("plant", "add_disease12"),
        ("drop_random12", "drop_disease12")]                  # > 0: removing disease directions costs more
    G = pd.DataFrame([dict(comparison=f"{a} - {b}", test=test, **S11._gain(Bx, C, a, b, S1.KS))
                      for a, b in comps for test, (C, Bx) in tests.items()])
    OUT.mkdir(parents=True, exist_ok=True)
    G.to_csv(OUT / "disease_dirs.csv", index=False)
    get = lambda c: G[(G.comparison == c) & (G.test == "ISIC 2018 test")].iloc[0]
    beats = lambda c: bool(get(c).lo > 0)
    suff = beats("add_disease12 - imagenet") and beats("add_disease12 - add_random12") and \
        beats("add_disease12 - add_species12")
    need = beats("drop_random12 - drop_disease12")
    share = {d: get(f"add_disease{d} - imagenet").gain / get("plant - imagenet").gain for d in (4, 12)}
    reading = {(True, True): "The transfer lives in a few disease directions: adding them to ImageNet transfers it, "
                             "and removing them takes it away.",
               (True, False): "A few disease directions carry transferable signal, but the gain is not confined to "
                              "them.",
               (False, True): "Removing the disease directions hurts, but adding them alone does not transfer the "
                              "gain.",
               (False, False): "The transfer is not concentrated in a few disease directions."}[suff, need]
    L = ["Disease directions (experiments/what_carries_the_gain/disease_directions.py; tests in a written plan): healthy-vs-diseased "
         f"PlantVillage networks, seeds {SEEDS}; CLS readout; gains in balanced-accuracy points (mean over k, 95% CI, "
         "seed x split cells positive).", "",
         G.assign(txt=[S11._txt(r) for _, r in G.iterrows()]).pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{a} - {b}" for a, b in comps]).to_string(), "",
         f"Adding 12 disease directions beats ImageNet-only, random and species directions (ISIC): {suff}.",
         f"Removing 12 disease directions costs more than removing 12 random ones (ISIC): {need}.",
         "Share of the full plant gain recovered on ISIC: "
         + ", ".join(f"{d} disease directions {100 * s:.0f}%" for d, s in share.items()) + ".", "",
         "Reading: " + reading]
    txt = "\n".join(L)
    (OUT / "disease_dirs.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
def _run(cond, t, y, splits, ye):
    """Correctness (draws x images) per (split, k) on the HAM10000 test lesions and on ISIC."""
    import warnings
    warnings.filterwarnings("ignore")
    Xh, dims = features(cond, t, "ham")
    Xe, _ = features(cond, t, "isic_test")
    ham, isic = {}, {}
    for sp, split in splits.items():
        te = split["te"]
        for k in S1.KS:
            h, e = [], []
            for idx in split["shots"][k]:
                z = _standardizer(Xh[idx], dims)
                clf = _lr_fit(z(Xh[idx]), y[idx])
                h.append(clf.predict(z(Xh[te])) == y[te])
                e.append(clf.predict(z(Xe)) == ye)
            ham[sp, k], isic[sp, k] = np.array(h), np.array(e)
    return cond, t, ham, isic


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "evaluate"])
    a = ap.parse_args()
    extract() if a.step == "extract" else evaluate()
