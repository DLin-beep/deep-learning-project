"""Does cropping the second leaf dataset so that each leaf fills the frame close the gap to PlantVillage?

The tests and decision rules were fixed before any run. DINO ViT-S, trained as in
e1_screen.py, 6 seeds.
  leaf_disease_crop  diseased vs healthy, on the same images per seed as the uncropped leaf network
                     (e5_second_leaf_dataset.py), each cut from the full photo so the leaf fills the frame
Steps (SLURM jobs in longleaf/5_good_sources/leaf_crop/):
  crop             leaf boxes, crops, contact sheets (CPU)
  check            the sampler (CPU)
  train --task i   one seed (GPU; i in 0-5)
  features         HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA features of the new networks (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             few-shot gains on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  summarize        -> pilot/out_s20/summary.txt (CPU)
"""
import argparse
import itertools
import json
import os
import random
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e5_abnormality_sources as S11    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s20"
B = "vits_dino"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
NEW = S1.STAGE20_SOURCES
RUNS = list(itertools.product(NEW, SEEDS))
CONDS = [f"{s}_s{t}" for s, t in RUNS]
FAMS = NEW + ["leaf_disease", "plant_n1350"]
SKIN_TESTS = ["pad_ufes20", "hiba_derm"]
LEARNT, WARM, MARGIN, MIN_SHARE, SIZE = 0.75, 0.04, 0.10, 0.005, 256


# ---------------------------------------------------------------- crops
def leaf_box(a):
    """Box (x0, y0, x1, y1) around the leaf in a small copy (h x w x 3 floats in [0, 1]), or None.

    Leaf pixels are those whose mean of red and green exceeds blue by more than WARM. The cloth is bluish grey, and
    leaf tissue (green, yellow or brown) is not. The mask is opened and hole-filled, and the box is that of the largest
    component. None if that covers less than MIN_SHARE of the photo. An earlier rule, distance from the border's
    median colour, also took the cloth's lit centre. It was replaced after a preview, before any training."""
    from scipy import ndimage
    m = ndimage.binary_opening((a[..., 0] + a[..., 1]) / 2 - a[..., 2] > WARM, iterations=2)
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    if sizes.max() < MIN_SHARE * m.size:
        return None
    r, c = np.nonzero(lab == int(np.argmax(sizes)) + 1)
    return c.min(), r.min(), c.max() + 1, r.max() + 1


def _crop_leaf(job):
    """Crop one photo to its leaf (10% margin, square, inside the photo), or copy the letterboxed whole photo if no
    leaf is found. Returns whether a leaf was found, and the crop's side as a share of the photo's shorter side."""
    from PIL import Image, ImageOps
    src, dst, whole = job
    img = Image.open(src)
    img.draft("RGB", (img.width // 4, img.height // 4))          # decode at a quarter of the size: enough for 256 px
    img = ImageOps.exif_transpose(img).convert("RGB")
    W, H = img.size
    small = np.asarray(img.resize((W // 4, H // 4), Image.BILINEAR), dtype=np.float64) / 255   # 1/16 of the photo
    b = leaf_box(small)
    if b is None:
        shutil.copyfile(whole, dst)
        return False, 1.0
    s = W / small.shape[1]
    x0, y0, x1, y1 = (v * s for v in b)
    side = min(max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN), W, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, y0 = float(np.clip(cx - side / 2, 0, W - side)), float(np.clip(cy - side / 2, 0, H - side))
    img.crop((round(x0), round(y0), round(x0 + side), round(y0 + side))).resize((SIZE, SIZE), Image.LANCZOS) \
        .save(dst, quality=95)
    return True, side / min(W, H)


def crop():
    import e5_prepare_abnormality_sources as PR
    src, dst = P.DATA / "leaf256", P.DATA / "leaf256crop"
    dst.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(src / "index.csv")
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        res = pool.map(_crop_leaf, [(r.src, str(dst / r.path), str(src / r.path)) for r in idx.itertuples()],
                       chunksize=8)
    idx["leaf_found"], idx["crop_side"] = [f for f, _ in res], [s for _, s in res]
    idx.to_csv(dst / "index.csv", index=False)
    rng = np.random.RandomState(0)
    for c, g in idx.groupby("condition"):
        PR.sheet([str(dst / p) for p in rng.permutation(g.path.values)], OUT / "sheets" / f"leafcrop_{c}.jpg")
    side = idx.crop_side[idx.leaf_found]
    txt = (f"cropped {int(idx.leaf_found.sum())} of {len(idx)} photos to the leaf ({int((~idx.leaf_found).sum())} kept "
           f"whole); crop side as a share of the photo's height: median {side.median():.2f}, 10-90% "
           f"{side.quantile(0.1):.2f}-{side.quantile(0.9):.2f}")
    (OUT / "crop_stats.txt").write_text(txt)
    print(txt, flush=True)


# ---------------------------------------------------------------- checks, training, evaluation
def check():
    """Fails before any GPU time if the sampler is wrong."""
    for t in (0, 3):
        a, ca = S1.source_items("leaf_disease_crop", random.Random(t))
        b, cb = S1.source_items("leaf_disease", random.Random(t))
        assert ca == cb and [y for _, y in a] == [y for _, y in b], "labels differ from the uncropped leaves"
        assert [Path(f).name for f, _ in a] == [Path(f).name for f, _ in b], "other images than the uncropped leaves"
        assert len(a) == S1.N_LEAF and all(Path(f).exists() for f, _ in a), "a crop is missing"
    held = S1.heldout_items("leaf_disease_crop", a, 3)
    assert held and all(Path(f).exists() for f, _ in held) and not {f for f, _ in held} & {f for f, _ in a}
    print(f"leaf_disease_crop: {len(a)} images, {len(held)} held out, same images and labels as uncropped leaves; OK")


def features():
    for t in ["ham", "isic_test"] + SKIN_TESTS:
        S4.extract_conditions(B, t, CONDS)


def skin():
    """Few-shot gains on PAD-UFES-20 and HIBA, computed as for the uncropped leaves (e5_second_leaf_dataset.py)."""
    from joblib import Parallel, delayed
    import e6_other_lesion_targets as G
    S1.KS = G.KS                                     # make_splits draws shots for the module's k values
    conds = ["imagenet"] + [S11._name(f, s) for f in FAMS for s in SEEDS]
    comps = [(f, "imagenet") for f in FAMS] + [("leaf_disease_crop", "leaf_disease"),
                                               ("leaf_disease_crop", "plant_n1350")]
    rows = []
    for t in SKIN_TESTS:
        tab = pd.read_csv(S4.OUT / "cache" / f"{t}_index.csv")
        y, g = tab.y.values, tab.group.values
        nc = int(y.max()) + 1
        splits = S1.make_splits(y, g, nc)
        jobs = [(c, r) for c in conds for r in S1.readouts(B)]
        out = Parallel(n_jobs=S1.cpus(), verbose=2)(
            delayed(S1._eval_job)(S4.OUT / B / t / f"feats_{c}.npz", B, c, r, splits, y, nc, G.KS) for c, r in jobs)
        res = {}
        for (c, r), (_, rr) in zip(jobs, out):
            res.setdefault(c, {}).update(rr)
        yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
        C = {}
        for c in conds:
            S, C[c] = res[c], {}
            for sp, k in itertools.product(S1.SPLITS, G.KS):
                r = max(S1.readouts(B), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
                C[c][sp, k] = S[f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]
        Bx = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, nc, SEEDS)
        rows += [dict(test=t, comparison=f"{a} - {b}", **S11._gain(Bx, C, a, b, G.KS)) for a, b in comps]
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "skin_gains.csv", index=False)
    print(D.to_string(), flush=True)


def summarize():
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    conds = ["imagenet"] + [S11._name(f, t) for f in FAMS for t in SEEDS]
    ham = S11._correct("ham", conds, yte)
    isic = {}
    for c in conds:
        E = np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz")
        isic[c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"ISIC 2018 test": (isic, S4._boot_ext(len(ye), ye, SEEDS)),
             "HAM10000": (ham, S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7,
                                        SEEDS))}
    comps = [(f, "imagenet") for f in FAMS] + [("leaf_disease_crop", "leaf_disease"),
                                               ("leaf_disease_crop", "plant_n1350")]
    G = pd.DataFrame([dict(comparison=f"{a} - {b}", test=t, **S11._gain(Bx, C, a, b, S1.KS))
                      for a, b in comps for t, (C, Bx) in tests.items()])
    G["txt"] = [S11._txt(r) for _, r in G.iterrows()]
    skin = pd.read_csv(OUT / "skin_gains.csv")
    skin["txt"] = [S11._txt(r) for _, r in skin.iterrows()]
    learn = pd.DataFrame([dict(source=f, seed=t, heldout_ba=json.load(open(S1.OUT / B / "ckpt" / f"{f}_s{t}.json"))
                               .get("heldout_ba")) for f in NEW for t in SEEDS])
    learn["heldout_ba"] = learn.heldout_ba.astype(float)
    learnt = bool(learn.heldout_ba.mean() >= LEARNT)
    get = lambda c: G[(G.comparison == c) & (G.test == "ISIC 2018 test")].iloc[0]
    rules = [("P1", "the cropped leaves beat the uncropped leaves", get("leaf_disease_crop - leaf_disease").lo > 0),
             ("P2", "the cropped leaves are within 1 point of PlantVillage at 1,350 (lower CI bound above -1.0)",
              get("leaf_disease_crop - plant_n1350").lo > -1.0)]
    V = pd.DataFrame([dict(rule=r, test=t, learnt=learnt, criterion_met=bool(h), holds=learnt and bool(h))
                      for r, t, h in rules]).set_index("rule")
    H = V.holds
    reading = ("Not readable: the cropped-leaf task was not learnt." if not learnt else
               "Framing explains PlantVillage's edge: leaf-disease photos that fill the frame match PlantVillage."
               if H["P1"] and H["P2"] else "Filling the frame helps, but PlantVillage keeps an edge." if H["P1"] else
               "Framing is not the lever.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("learnability", learn), ("gains", G), ("verdict", V.reset_index())]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    L = ["Leaves to Lesions -- the leaf-cropping test: does filling the frame close the gap to PlantVillage? (DINO "
         f"ViT-S; seeds {SEEDS}; tests fixed in pilot/5_good_sources/plan_leaf_crop.md before any run).", "",
         (OUT / "crop_stats.txt").read_text(), "",
         f"Was the task learnt? Held-out balanced accuracy (needs >= {LEARNT}):\n",
         learn.set_index("seed").heldout_ba.round(3).to_string(), "",
         "Gains in balanced-accuracy points (mean over k = 5/20/50, 95% CI, seed x split cells positive):\n",
         G.pivot(index="comparison", columns="test", values="txt").reindex([f"{a} - {b}" for a, b in comps])
         .to_string(), "", "Other skin test sets (k = 5/20):\n",
         skin.pivot(index="comparison", columns="test", values="txt").to_string(), "",
         "Pre-registered verdict (ISIC 2018 test):\n", V.to_string(), "", "Reading: " + reading]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["crop", "check", "train", "features", "evaluate", "skin", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "evaluate":
        S4.evaluate_conditions(B, "ham", ["imagenet"] + CONDS)
        S4.external(B, ["imagenet"] + CONDS)
    else:
        {"crop": crop, "check": check, "features": features, "skin": skin, "summarize": summarize}[a.step]()
