"""Do sources built for lesion-likeness, without plants, transfer to dermoscopy (stage 18)?

The tests and decision rules were fixed before any run. DINO ViT-S, trained as
in e1_screen.py, 6 seeds.
  fish_disease / fish_species  MatsyaDx-BD carp photos (Mendeley sxkynv9t7n v2, CC BY 4.0) cropped to the fish: skin
                               disease (red disease, ulcer syndrome) vs healthy, or species, on the same 1,350 images
  coil_blotch                  per seed, the 5,400 images of the COIL-100 control, half with painted blotches
Steps (SLURM jobs in longleaf/5_good_sources/lesion_like_sources/):
  fish             download, extract and index MatsyaDx-BD; 256 px letterboxed copies; the held-out fish (CPU)
  blotch           a blotched copy of every COIL-100 image, and contact sheets (CPU)
  crop             attention boxes, crops of the full photos, contact sheets and the background check (GPU)
  check            every sampler: sizes, labels, the same images across label sets, held-out sets (CPU)
  train --task i   one source x seed (GPU; i in 0-17)
  features         new networks on HAM10000 and ISIC 2018 test; new and reference networks on PAD-UFES-20 and HIBA (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             few-shot gains on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  summarize        -> pilot/out_s18/summary.txt (CPU)
"""
import argparse
import itertools
import json
import os
import random
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e5_abnormality_sources as S11    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s18"
B = "vits_dino"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
NEW = S1.STAGE18_SOURCES
RUNS = list(itertools.product(NEW, SEEDS))
CONDS = [f"{s}_s{t}" for s, t in RUNS]
REFS = ["plant_n1350", "plant_disease2", "coil", "visa_defect", "fruit_quality_crop"]
SKIN_TESTS = ["pad_ufes20", "hiba_derm"]
SKIN_FAMS = NEW + ["coil", "plant_n1350", "plant_disease2"]
LEARNT, CONFOUND = 0.75, 0.80
SIZE = 256
FISH = P.DATA / "matsyadx"
URL = "https://data.mendeley.com/public-files/datasets/sxkynv9t7n/files/{}/file_downloaded"
FILES = {"Bacterial Red Diseases.7z": ("11ea1958-3bd4-4478-9fed-3397cb561a7c", 1568453572),
         "Epizootic Ulcerative Syndrome (EUS).7z": ("62c870a3-d382-406a-a1be-ba81e2ac239c", 740327165),
         "Healthy Fish.7z": ("40b231a8-fc58-4f8e-ad8e-8fe02bcb633d", 2417563204),
         "metadata.csv": ("7f16641f-9c5b-495c-aae8-67feee507538", 484362)}   # gill disease is left out
HEALTHY, SKIN_DISEASES = "Healthy Fish", ["Bacterial Red Diseases", "Epizootic Ulcerative Syndrome (EUS)"]
SHORT = {HEALTHY: "healthy", SKIN_DISEASES[0]: "red", SKIN_DISEASES[1]: "eus"}
PALETTE = np.array([[0.42, 0.27, 0.16], [0.58, 0.24, 0.17], [0.20, 0.17, 0.15], [0.68, 0.53, 0.28]])


# ---------------------------------------------------------------- fish
def unpack(archive, dest):
    """Extract a .7z after checking that no member is absolute, climbs out with '..', or is a link."""
    done = dest / f".{archive.stem}.done"
    if done.exists():
        return
    lines = subprocess.run(["7z", "l", "-slt", str(archive)], check=True, capture_output=True,
                           text=True).stdout.splitlines()
    body = lines[lines.index("----------") + 1:]
    names = [x[len("Path = "):] for x in body if x.startswith("Path = ")]
    bad = [n for n in names if n.startswith(("/", "\\")) or ".." in Path(n.replace("\\", "/")).parts]
    links = [x for x in body if x.startswith("Attributes = ") and "lrwx" in x]
    if bad or links:
        raise ValueError(f"unsafe members in {archive.name}: {bad[:3]} {links[:3]}")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["7z", "x", "-y", f"-o{dest}", str(archive)], check=True, stdout=subprocess.DEVNULL)
    done.touch()


def heldout_fish(df):
    """6 held-out fish: 2 per condition, each species twice overall (seed 7)."""
    rs = np.random.RandomState(7)
    species = sorted(df.species.unique())
    chosen = []
    for cond, pair in zip([HEALTHY] + SKIN_DISEASES, [(0, 1), (1, 2), (2, 0)]):
        for s in pair:
            ids = sorted(df[(df.condition == cond) & (df.species == species[s])].specimen.unique()) or \
                sorted(set(df[df.condition == cond].specimen) - set(chosen))
            chosen.append(ids[rs.randint(len(ids))])
    return df.specimen.isin(chosen).values


def fish():
    import e5_prepare_abnormality_sources as PR
    for name, (fid, size) in FILES.items():
        PR.fetch(URL.format(fid), FISH / name, size)
    raw = FISH / "raw"
    for name in FILES:
        if name.endswith(".7z"):
            unpack(FISH / name, raw)
    meta = pd.read_csv(FISH / "metadata.csv")
    meta = meta[meta.health_condition.isin([HEALTHY] + SKIN_DISEASES)].reset_index(drop=True)
    found = {(p.parent.name, p.name): p for p in raw.rglob("*") if p.suffix.lower() in S1.IMG_EXTS}
    key = [(Path(p).parent.name, Path(p).name) for p in meta.image_path]
    hit = np.array([k in found for k in key])
    print(f"metadata rows {len(meta)}, matched to files {hit.sum()}", flush=True)
    assert hit.mean() > 0.98, "over 2% of the metadata rows have no file"
    meta = meta[hit].reset_index(drop=True)
    df = pd.DataFrame(dict(path=[f"{i:05d}.jpg" for i in range(len(meta))],
                           src=[str(found[k]) for k, h in zip(key, hit) if h], condition=meta.health_condition,
                           species=meta.fish_category, specimen=meta.specimen_id))
    assert (df.groupby("specimen")[["condition", "species"]].nunique() == 1).all().all(), "a fish in two classes"
    root = P.DATA / "fish256"
    root.mkdir(parents=True, exist_ok=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        wh = pool.map(PR._save, [(s, str(root / p), "letterbox") for s, p in zip(df.src, df.path)], chunksize=8)
    df["w"], df["h"] = [w for w, _ in wh], [h for _, h in wh]
    df["heldout"] = heldout_fish(df)
    df.to_csv(root / "index.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    inv = df.groupby(["condition", "species"]).agg(images=("path", "size"), fish=("specimen", "nunique"))
    inv["heldout_fish"] = df[df.heldout].groupby(["condition", "species"]).specimen.nunique()
    inv = inv.fillna(0).astype(int)
    txt = (f"MatsyaDx-BD, skin disease and healthy: {len(df)} images of {df.specimen.nunique()} fish\n"
           + inv.to_string() + "\nheld-out fish: " + ", ".join(sorted(df[df.heldout].specimen.unique())) + "\n"
           + "photo sizes: " + str(df.assign(s=df.w.astype(str) + "x" + df.h.astype(str)).s.value_counts()
                                   .head(3).to_dict()))
    (OUT / "fish_inventory.txt").write_text(txt)
    print(txt, flush=True)


def full_box(r):
    """Map a box on the 256 px letterboxed copy to the full photo's pixels, kept square and inside the photo."""
    s = SIZE / max(r.w, r.h)
    ox, oy = (SIZE - max(1, round(r.w * s))) // 2, (SIZE - max(1, round(r.h * s))) // 2
    side = min((r.x1 - r.x0) / s, r.w, r.h)
    cx, cy = ((r.x0 + r.x1) / 2 - ox) / s, ((r.y0 + r.y1) / 2 - oy) / s
    x0, y0 = float(np.clip(cx - side / 2, 0, r.w - side)), float(np.clip(cy - side / 2, 0, r.h - side))
    return [int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))]


def _crop_full(job):
    from PIL import Image, ImageOps
    src, dst, b = job
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    img.crop(tuple(b)).resize((SIZE, SIZE), Image.LANCZOS).save(dst, quality=95)


@torch.no_grad()
def crop():
    """Crop each fish with the attention rule of e5_fruit_crop.py. The boxes come from the letterboxed copies, and the
    crops are cut from the full photos."""
    import e5_fruit_crop as FC
    import e5_prepare_abnormality_sources as PR
    from PIL import Image, ImageDraw
    src, dst = P.DATA / "fish256", P.DATA / "fish256crop"
    dst.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(src / "index.csv")
    dev = P.device()
    m = S1.build(B, "imagenet").eval().to(dev)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).to(dev) for v in S1.norm_stats(B))
    A = np.concatenate([FC.cls_attention(m, FC._load([src / p for p in idx.path[s:s + 256]]).to(dev).float()
                                         .div_(255), mean, std) for s in range(0, len(idx), 256)])
    idx[["x0", "y0", "x1", "y1"]] = np.array([FC.box(a) for a in A])
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        pool.map(_crop_full, [(r.src, str(dst / r.path), full_box(r)) for r in idx.itertuples()], chunksize=8)
    idx.to_csv(dst / "index.csv", index=False)

    sheets = OUT / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    for c, g in idx.groupby("condition"):
        PR.sheet([str(dst / p) for p in rng.permutation(g.path.values)], sheets / f"fish_crop_{SHORT[c]}.jpg")
    pick, thumb = rng.choice(len(idx), 36, replace=False), 128
    out = Image.new("RGB", (6 * thumb, 6 * thumb), "white")
    for i, j in enumerate(pick):
        img = Image.open(src / idx.path[j]).convert("RGB")
        ImageDraw.Draw(img).rectangle([int(v) for v in idx.loc[j, ["x0", "y0", "x1", "y1"]]], outline=(255, 0, 0),
                                      width=4)
        out.paste(img.resize((thumb, thumb)), ((i % 6) * thumb, (i // 6) * thumb))
    out.save(sheets / "fish_boxes.jpg", quality=90)
    side = idx.x1 - idx.x0
    print(f"cropped {len(idx)} photos; box side (px of 256): median {side.median():.0f}, "
          f"10-90% {side.quantile(0.1):.0f}-{side.quantile(0.9):.0f}", flush=True)
    background(idx, m, mean, std)


@torch.no_grad()
def background(idx, m, mean, std):
    """How much the background alone predicts the labels. Logistic regression, 5-fold cross-validated and grouped by
    fish, on ImageNet DINO ViT-S CLS features of the letterboxed photo, of the photo with the fish box greyed out, and
    of the crop."""
    import e5_fruit_crop as FC
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    grey = torch.tensor(P.MEAN).view(3, 1, 1).to(mean.device)
    feats = {k: [] for k in ["full photo", "background only (fish greyed out)", "fish only (crop)"]}
    for s in range(0, len(idx), 256):
        rows = idx.iloc[s:s + 256]
        full = FC._load([P.DATA / "fish256" / p for p in rows.path]).to(mean.device).float().div_(255)
        bg = full.clone()
        for i, r in enumerate(rows.itertuples()):
            x0, y0, x1, y1 = (int(round(v * 224 / SIZE)) for v in (r.x0, r.y0, r.x1, r.y1))
            bg[i, :, y0:y1, x0:x1] = grey
        fish_only = FC._load([P.DATA / "fish256crop" / p for p in rows.path]).to(mean.device).float().div_(255)
        for k, x in zip(feats, [full, bg, fish_only]):
            feats[k].append(S1.stage_features(B, m, (x - mean) / std)["cls"].float().cpu().numpy())
    tasks = {"skin disease vs healthy": (idx.condition != HEALTHY).values.astype(int),
             "species": pd.factorize(idx.species, sort=True)[0]}
    rows = []
    for (k, F), (task, y) in itertools.product({k: np.concatenate(v) for k, v in feats.items()}.items(),
                                               tasks.items()):
        for f, (tr, te) in enumerate(GroupKFold(5).split(F, y, idx.specimen.values)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(F[tr], y[tr])
            pred = clf.predict(F[te])
            rows.append(dict(input=k, task=task, fold=f + 1,
                             ba=np.mean([(pred[y[te] == c] == c).mean() for c in np.unique(y[te])])))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "fish_background.csv", index=False)
    print(D.groupby(["task", "input"]).ba.mean().unstack().round(3).to_string(), flush=True)


# ---------------------------------------------------------------- blotches
def object_mask(a):
    """Mask of the object on COIL-100's dark-grey background.

    Object pixels are more than 0.1 (RGB distance) from the border's median colour, opened and hole-filled, keeping
    components of at least 10% of the largest. An earlier rule, luminance above 0.08, took the whole image, because
    the background is about 0.1. It was replaced after the contact sheet, before any training."""
    from scipy import ndimage
    border = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3),
                             a[:, -4:].reshape(-1, 3)])
    m = np.linalg.norm(a - np.median(border, 0), axis=2) > 0.1
    m = ndimage.binary_fill_holes(ndimage.binary_opening(m, iterations=2))
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.flatnonzero(sizes >= 0.1 * sizes.max()))


def paint(a, rs):
    """Paint 1-3 irregular, soft-edged, brownish or dark blotches on the object of a COIL-100 image (h x w x 3 floats
    in [0, 1]). Each has a radius of 5-12% of the image width and is kept to the object. Returns the image, the number
    of blotches and the painted area in pixels."""
    from scipy import ndimage
    h, w, _ = a.shape
    lum = a @ np.array([0.299, 0.587, 0.114])
    obj = object_mask(a)
    yy, xx = np.mgrid[:h, :w]
    central = (abs(yy - h / 2) < 0.3 * h) & (abs(xx - w / 2) < 0.3 * w)
    for cand in (ndimage.binary_erosion(obj, iterations=3) & central, obj, central):
        pts = np.argwhere(cand)
        if len(pts):
            break
    out, total, n = a.copy(), np.zeros((h, w), bool), rs.randint(1, 4)
    for _ in range(n):
        cy, cx = pts[rs.randint(len(pts))]
        r = rs.uniform(0.05, 0.12) * w
        noise = ndimage.gaussian_filter(rs.randn(h, w), r / 2)
        d = np.hypot(yy - cy, xx - cx) / r
        lab, _ = ndimage.label(d < 1 + 0.35 * noise / (noise.std() + 1e-8))
        blob = (lab == lab[cy, cx]) if lab[cy, cx] else d < 1
        if obj.any():
            blob &= obj
        total |= blob
        alpha = (ndimage.gaussian_filter(blob.astype(float), 1.0) * rs.uniform(0.75, 0.95))[..., None]
        mottle = ndimage.gaussian_filter(rs.randn(h, w), 1.5)
        mottle = 1 + 0.12 * mottle / (mottle.std() + 1e-8)
        colour = PALETTE[rs.randint(len(PALETTE))] * rs.uniform(0.85, 1.1) * ((0.35 + 0.65 * lum) * mottle)[..., None]
        out = out * (1 - alpha) + np.clip(colour, 0, 1) * alpha
    return np.clip(out, 0, 1), n, int(total.sum())


def _blotch_one(job):
    from PIL import Image
    src, dst, i = job
    out, n, area = paint(np.asarray(Image.open(src).convert("RGB"), dtype=np.float64) / 255, np.random.RandomState(i))
    Image.fromarray((out * 255).round().astype(np.uint8)).save(dst)
    return n, area


def blotch():
    from PIL import Image
    src = sorted((P.DATA / "coil100" / "coil-100").glob("obj*__*.png"))
    dst = P.DATA / "coil100_blotch"
    dst.mkdir(parents=True, exist_ok=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        res = pool.map(_blotch_one, [(str(p), str(dst / p.name), i) for i, p in enumerate(src)], chunksize=64)
    df = pd.DataFrame(dict(file=[p.name for p in src], blotches=[n for n, _ in res], area_px=[a for _, a in res]))
    df.to_csv(dst / "index.csv", index=False)
    sheets = OUT / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    pick, thumb = np.random.RandomState(0).choice(len(src), 18, replace=False), 128
    out = Image.new("RGB", (6 * thumb, 6 * thumb), "white")
    for i, j in enumerate(pick):                     # clean and blotched side by side
        for k, root in enumerate([src[j].parent, dst]):
            out.paste(Image.open(root / src[j].name).convert("RGB").resize((thumb, thumb)),
                      (((2 * i + k) % 6) * thumb, ((2 * i + k) // 6) * thumb))
    out.save(sheets / "coil_blotch_pairs.jpg", quality=90)
    print(f"blotched {len(df)} images: blotches {df.blotches.value_counts().sort_index().to_dict()}; painted area "
          f"(px of 128 x 128) median {df.area_px.median():.0f}, 10-90% {df.area_px.quantile(0.1):.0f}-"
          f"{df.area_px.quantile(0.9):.0f}, none {int((df.area_px == 0).sum())}", flush=True)


# ---------------------------------------------------------------- checks, training, evaluation
def check():
    """Fails before any GPU time if a sampler is wrong."""
    rows = []
    for s in NEW:
        items, classes = S1.source_items(s, random.Random(0))
        files, y = [f for f, _ in items], np.array([c for _, c in items])
        n = S1.N_FISH if s.startswith("fish") else S1.N_SOURCE
        assert len(files) == n and len(set(files)) == n, f"{s}: {len(files)} images, expected {n}"
        assert all(Path(f).exists() for f in files), f"{s}: a file is missing"
        assert y.min() >= 0 and y.max() < len(classes), f"{s}: a label outside the {len(classes)} classes"
        held = S1.heldout_items(s, items, 0)
        yh = np.array([c for _, c in held])
        assert not {Path(f).name for f, _ in held} & {Path(f).name for f in files}, f"{s}: held-out overlaps training"
        assert len(set(yh)) == len(classes), f"{s}: a class is missing from the held-out set"
        rows.append(dict(source=s, images=n, classes=len(classes), heldout=len(held),
                         train_share_1=round(float((y == 1).mean()), 3),
                         heldout_share_1=round(float((yh == 1).mean()), 3)))
    draw = lambda s, t: [f for f, _ in S1.source_items(s, random.Random(t))[0]]
    for t in (0, 3):
        assert draw("fish_disease", t) == draw("fish_species", t), "fish label sets draw different images"
        assert sorted(Path(f).name for f in draw("coil_blotch", t)) == sorted(Path(f).name for f in draw("coil", t)), \
            "coil_blotch draws other views than the COIL-100 control"
    items, _ = S1.source_items("coil_blotch", random.Random(0))
    share = pd.Series([y for _, y in items]).groupby([Path(f).name.split("__")[0] for f, _ in items]).mean()
    assert share.eq(0.5).all(), "blotches are not half of every object's views"
    tab = S1._fish_table()
    assert tab[tab.heldout].specimen.nunique() == 6 and not set(tab[tab.heldout].specimen) & set(
        tab[~tab.heldout].specimen), "bad held-out fish"
    print(pd.DataFrame(rows).to_string(index=False))
    print("held-out fish:", tab[tab.heldout].groupby(["condition", "species"]).specimen.unique().to_dict())
    print("species x condition (images):\n", pd.crosstab(tab.species, tab.condition).to_string())
    print("all samplers OK")


def features():
    for t in ["ham", "isic_test"]:
        S4.extract_conditions(B, t, CONDS)
    for t in SKIN_TESTS:
        S4.extract_conditions(B, t, ["imagenet"] + [S11._name(f, s) for f in SKIN_FAMS for s in SEEDS])


def skin():
    """Few-shot gains on PAD-UFES-20 and HIBA, computed as in e6_other_lesion_targets.py."""
    from joblib import Parallel, delayed
    import e6_other_lesion_targets as G
    S1.KS = G.KS                                     # make_splits draws shots for the module's k values
    conds = ["imagenet"] + [S11._name(f, s) for f in SKIN_FAMS for s in SEEDS]
    comps = [(f, "imagenet") for f in SKIN_FAMS] + [("fish_disease", "fish_species"), ("coil_blotch", "coil"),
                                                     ("fish_disease", "plant_n1350"), ("coil_blotch", "plant_disease2")]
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
    fams = NEW + REFS
    conds = ["imagenet"] + [S11._name(f, t) for f in fams for t in SEEDS]
    ham = S11._correct("ham", conds, yte)
    isic = {}
    for c in conds:
        E = np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz")
        isic[c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"ISIC 2018 test": (isic, S4._boot_ext(len(ye), ye, SEEDS)),
             "HAM10000": (ham, S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7,
                                        SEEDS))}
    comps = [(f, "imagenet") for f in fams] + [
        ("fish_disease", "fish_species"), ("fish_disease", "visa_defect"), ("fish_disease", "fruit_quality_crop"),
        ("coil_blotch", "coil"), ("fish_disease", "plant_n1350"), ("coil_blotch", "plant_disease2")]
    G = pd.DataFrame([dict(comparison=f"{a} - {b}", test=t, **S11._gain(Bx, C, a, b, S1.KS))
                      for a, b in comps for t, (C, Bx) in tests.items()])
    G["txt"] = [S11._txt(r) for _, r in G.iterrows()]
    skin = pd.read_csv(OUT / "skin_gains.csv")
    skin["txt"] = [S11._txt(r) for _, r in skin.iterrows()]
    learn = pd.DataFrame([dict(source=f, seed=t, heldout_ba=json.load(open(S1.OUT / B / "ckpt" / f"{f}_s{t}.json"))
                               .get("heldout_ba")) for f in NEW for t in SEEDS])
    learn["heldout_ba"] = learn.heldout_ba.astype(float)
    learnt = learn.groupby("source").heldout_ba.mean()
    ok = lambda *fs: all(learnt.get(f, np.nan) >= LEARNT for f in fs)
    bg = pd.read_csv(OUT / "fish_background.csv").groupby(["task", "input"]).ba.mean().unstack()
    confounded = bool(bg.loc["skin disease vs healthy", "background only (fish greyed out)"] >= CONFOUND)

    get = lambda c: G[(G.comparison == c) & (G.test == "ISIC 2018 test")].iloc[0]
    beats = lambda c: bool(get(c).lo > 0)
    ahead = lambda c: all(skin[(skin.comparison == c) & (skin.test == t)].iloc[0].gain > 0 for t in SKIN_TESTS)
    rules = [("F1", "fish_disease beats ImageNet-only", ["fish_disease"], beats("fish_disease - imagenet")),
             ("F2", "fish_disease beats fish_species", ["fish_disease", "fish_species"],
              beats("fish_disease - fish_species")),
             ("F3", "fish_disease beats VisA defects", ["fish_disease"], beats("fish_disease - visa_defect")),
             ("C1", "coil_blotch beats ImageNet-only", ["coil_blotch"], beats("coil_blotch - imagenet")),
             ("C2", "coil_blotch beats COIL-100 object labels", ["coil_blotch"], beats("coil_blotch - coil")),
             ("Better: fish", "fish_disease beats PlantVillage at 1,350 and is ahead on PAD-UFES-20 and HIBA",
              ["fish_disease"], beats("fish_disease - plant_n1350") and ahead("fish_disease - plant_n1350")),
             ("Better: blotches", "coil_blotch beats PlantVillage at 5,400 and is ahead on PAD-UFES-20 and HIBA",
              ["coil_blotch"], beats("coil_blotch - plant_disease2") and ahead("coil_blotch - plant_disease2"))]
    V = pd.DataFrame([dict(rule=r, test=t, learnt=ok(*n), ci_above_zero=bool(h), holds=ok(*n) and bool(h))
                      for r, t, n, h in rules]).set_index("rule")
    H = V.holds
    if not ok("fish_disease", "fish_species"):
        rf = "Not readable: a fish task was not learnt."
    elif H["F1"] and H["F2"]:
        rf = ("Real lesions on animal skin transfer through the disease labels, and more than manufacturing defects. "
              "Lesion-likeness is a lever." if H["F3"] else "Fish disease transfers through its labels, but "
              "lesion-likeness is not shown to be the lever.")
    else:
        rf = "Fish photos help, but not through the disease labels." if H["F1"] else "Diseased fish do not transfer."
    if confounded:
        rf += f" Marked as possibly confounded: the background alone predicts skin disease at >= {CONFOUND}."
    rc = ("Not readable: the blotch task was not learnt." if not ok("coil_blotch") else
          "A source built from the rules works: painted blotches transfer through the blotch labels."
          if H["C1"] and H["C2"] else "Blotched objects help, but no more than the same objects labelled by name."
          if H["C1"] else "Painted blotches do not transfer.")
    better = [f for f in ["fish", "blotches"] if H[f"Better: {f}"]]
    rb = (f"A better source than PlantVillage: {' and '.join(better)}." if better else
          "Neither new source beats PlantVillage.")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("learnability", learn), ("gains", G), ("verdict", V.reset_index())]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    order = [f"{a} - {b}" for a, b in comps]
    L = [f"Leaves to Lesions -- stage 18: sources built for lesion-likeness, without plants (DINO ViT-S; seeds "
         f"{SEEDS}; stage 1's recipe; tests fixed in pilot/5_good_sources/plan_lesion_like_sources.md before any run).", "",
         f"Was each source task learnt? Held-out balanced accuracy (needs >= {LEARNT}):\n",
         learn.pivot(index="source", columns="seed", values="heldout_ba").assign(mean=learnt).round(3).to_string(), "",
         "Fish background check (ImageNet DINO ViT-S CLS features, logistic regression, 5-fold CV grouped by fish; "
         "balanced accuracy, chance 0.50 / 0.33):\n", bg.round(3).to_string(), "",
         "Gains in balanced-accuracy points (mean over k = 5/20/50, 95% CI, seed x split cells positive):\n",
         G.pivot(index="comparison", columns="test", values="txt").reindex(order).to_string(), "",
         "Other skin test sets (k = 5/20):\n",
         skin.pivot(index="comparison", columns="test", values="txt").to_string(), "",
         "Pre-registered verdict (ISIC 2018 test; 'holds' needs the sources learnt and the paired CI above zero):\n",
         V.to_string(), "", "Reading, fish: " + rf, "Reading, blotches: " + rc, "Reading, better source: " + rb]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fish", "blotch", "crop", "check", "train", "features", "evaluate", "skin",
                                     "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "evaluate":
        S4.evaluate_conditions(B, "ham", ["imagenet"] + CONDS)
        S4.external(B, ["imagenet"] + CONDS)
    else:
        {"fish": fish, "blotch": blotch, "crop": crop, "check": check, "features": features, "skin": skin,
         "summarize": summarize}[a.step]()
