"""Does the FruitNet result of abnormality_sources.py (stage 11) come from the photos' backgrounds?

On the contact sheets, good and bad fruit were often photographed in different settings (good apples on colourful
surfaces or outdoors, bad ones mostly on a plain grey floor). A network could then learn the background instead of the
lesions. So networks are also trained on crops of the fruit, and the background alone is tested as a predictor of the
labels. Both checks were fixed before any transfer result of abnormality_sources.py was seen, and its
pre-registered FruitNet test is unchanged.
  attention   the ImageNet DINO ViT-S's last-block CLS attention (mean over heads, 14 x 14) of every FruitNet image
              -> data/fruit256crop/attention.npy (GPU)
  preview     the box rules in RULES drawn on 32 images, and each rule's box sizes, to choose RULE before any training
              (CPU). An earlier rule, the patches holding 60% of the attention, gave boxes of the whole image.
  crop        every FruitNet image cropped to the fruit with RULE: the 8-connected region, around the attention peak, of
              the most-attended patches (after a 3 x 3 smoothing), 10% margin, made square, resized to 256 px
              -> data/fruit256crop (same images, same held-out set), contact sheets in outputs/abnormality_sources/sheets_crop (CPU)
  train       fruit_quality_crop / fruit_type_crop: per seed, the same images as the uncropped variants; trained as in
              source_screen.py, 6 seeds (GPU; task 0-11)
  features    HAM10000 and ISIC 2018 test features (GPU)
  evaluate    few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  background  how much the background alone says. Logistic regression with 5-fold cross-validation, for bad vs good
              and for fruit type, on ImageNet DINO ViT-S CLS features of the full image, of the image with the fruit
              box filled with grey (background only), and of the crop (fruit only) (GPU)
  summarize   -> outputs/abnormality_sources/fruit_crop.txt, appended to the summary of abnormality_sources.py (CPU)
The reading is fixed in advance. The FruitNet result is robust to the background if, on the ISIC test set,
fruit_quality_crop - fruit_type_crop agrees with fruit_quality - fruit_type (both CIs above zero, both below, or both
spanning zero).
Usage (from the project root):
  python -I experiments/good_sources/fruit_crop.py attention | preview | crop | train --task i | features |
      evaluate | background | summarize"""
import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P     # noqa: E402
import source_screen as S1   # noqa: E402
import credibility_checks as S4   # noqa: E402

B = "vits_dino"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
SOURCES = S1.CROP_SOURCES
RUNS = list(itertools.product(SOURCES, SEEDS))
CONDS = [f"{s}_s{t}" for s, t in RUNS]
OUT = P.ROOT / "outputs" / "abnormality_sources"
SRC, DST = "fruit256", "fruit256crop"
SIZE, MARGIN = 256, 0.1
RULES = [0.25, 0.15, 0.10]              # share of the most-attended patches kept before taking the peak's region
RULE = RULES[1]                         # 0.15, chosen on the preview sheets before any cropped network was trained


@torch.no_grad()
def cls_attention(m, x, mean, std):
    """Last-block CLS-to-patch attention, mean over heads: (batch, 14, 14)."""
    attn = m.blocks[-1].attn
    attn.fused_attn = False                          # explicit softmax path, so the weights can be read
    got = []
    h = attn.attn_drop.register_forward_hook(lambda mod, inp, out: got.append(inp[0][:, :, 0, m.num_prefix_tokens:]))
    m.forward_features((x - mean) / std)
    h.remove()
    a = got[0].mean(1).float().cpu().numpy()
    n = int(round(np.sqrt(a.shape[1])))
    return a.reshape(len(a), n, n)


def box(a, top=None, size=SIZE):
    """Square box (x0, y0, x1, y1) in pixels around the attention peak's 8-connected region among the `top` share of
    most-attended patches (3 x 3 smoothed attention), plus a margin."""
    from scipy import ndimage
    top = RULE if top is None else top
    sm = ndimage.uniform_filter(a.astype(np.float64), 3, mode="nearest")
    lab, _ = ndimage.label(sm >= np.quantile(sm, 1 - top), structure=np.ones((3, 3)))
    r, c = np.nonzero(lab == lab[np.unravel_index(np.argmax(sm), sm.shape)])
    n = a.shape[0]
    s = size / n
    y0, y1, x0, x1 = r.min() * s, (r.max() + 1) * s, c.min() * s, (c.max() + 1) * s
    side = min(size, max(y1 - y0, x1 - x0) * (1 + 2 * MARGIN))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    y0, x0 = np.clip(cy - side / 2, 0, size - side), np.clip(cx - side / 2, 0, size - side)
    return [int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))]


def _crop(job):
    from PIL import Image
    src, dst, b = job
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Image.open(src).convert("RGB").crop(tuple(b)).resize((SIZE, SIZE), Image.LANCZOS).save(dst, quality=95)


def _load(paths, size=224):
    from PIL import Image
    return torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR))
                                      for p in paths])).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def attention():
    dev = P.device()
    idx = pd.read_csv(P.DATA / SRC / "index.csv")
    m = S1.build(B, "imagenet").eval().to(dev)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).to(dev) for v in S1.norm_stats(B))
    maps = [cls_attention(m, _load([P.DATA / SRC / p for p in idx.path[s:s + 256]]).to(dev).float().div_(255),
                          mean, std) for s in range(0, len(idx), 256)]
    (P.DATA / DST).mkdir(parents=True, exist_ok=True)
    np.save(P.DATA / DST / "attention.npy", np.concatenate(maps).astype(np.float32))


def preview(n=32):
    from PIL import Image, ImageDraw
    idx = pd.read_csv(P.DATA / SRC / "index.csv")
    A = np.load(P.DATA / DST / "attention.npy")
    pick = np.random.RandomState(1).choice(len(idx), n, replace=False)
    side, thumb = int(np.ceil(np.sqrt(n))), 128
    for top in RULES:
        out = Image.new("RGB", (side * thumb, side * thumb), "white")
        for i, j in enumerate(pick):
            img = Image.open(P.DATA / SRC / idx.path[j]).convert("RGB")
            ImageDraw.Draw(img).rectangle(box(A[j], top), outline=(255, 0, 0), width=4)
            out.paste(img.resize((thumb, thumb)), ((i % side) * thumb, (i // side) * thumb))
        (OUT / "sheets_crop").mkdir(parents=True, exist_ok=True)
        out.save(OUT / "sheets_crop" / f"preview_top{int(100 * top)}.jpg", quality=90)
        sides = np.array([b[2] - b[0] for b in (box(a, top) for a in A)])
        print(f"top {top:.2f}: box side (px of 256) median {np.median(sides):.0f}, 10-90% "
              f"{np.quantile(sides, 0.1):.0f}-{np.quantile(sides, 0.9):.0f}, full image {np.mean(sides >= SIZE):.0%}",
              flush=True)


def crop():
    import prepare_abnormality_sources as PR
    idx = pd.read_csv(P.DATA / SRC / "index.csv")
    A = np.load(P.DATA / DST / "attention.npy")
    boxes = [box(a) for a in A]
    idx[["x0", "y0", "x1", "y1"]] = np.array(boxes)
    jobs = [(str(P.DATA / SRC / p), str(P.DATA / DST / p), b) for p, b in zip(idx.path, boxes)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        pool.map(_crop, jobs, chunksize=64)
    idx.to_csv(P.DATA / DST / "index.csv", index=False)
    rng = np.random.RandomState(0)
    for (f, q), g in idx.groupby(["fruit", "quality"]):
        PR.sheet([str(P.DATA / DST / p) for p in rng.permutation(g.path.values)],
                 OUT / "sheets_crop" / f"{DST}_{f}_{q}.jpg")
    side = idx.x1 - idx.x0
    print(f"cropped {len(idx)} images; box side (px of 256): median {side.median():.0f}, "
          f"10-90% {side.quantile(0.1):.0f}-{side.quantile(0.9):.0f}", flush=True)


@torch.no_grad()
def background():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    dev = P.device()
    idx = pd.read_csv(P.DATA / DST / "index.csv")
    m = S1.build(B, "imagenet").eval().to(dev)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).to(dev) for v in S1.norm_stats(B))
    grey = torch.tensor(P.MEAN).view(1, 3, 1, 1).to(dev)
    feats = {k: [] for k in ["full image", "background only (fruit greyed out)", "fruit only (crop)"]}
    for s in range(0, len(idx), 256):
        rows = idx.iloc[s:s + 256]
        full = _load([P.DATA / SRC / p for p in rows.path]).to(dev).float().div_(255)
        bg = full.clone()
        for i, r in enumerate(rows.itertuples()):            # the fruit box, in 224 px coordinates
            x0, y0, x1, y1 = (int(round(v * 224 / SIZE)) for v in (r.x0, r.y0, r.x1, r.y1))
            bg[i, :, y0:y1, x0:x1] = grey[0]
        fruit = _load([P.DATA / DST / p for p in rows.path]).to(dev).float().div_(255)
        for k, x in zip(feats, [full, bg, fruit]):
            feats[k].append(S1.stage_features(B, m, (x - mean) / std)["cls"].float().cpu().numpy())
    rows = []
    for (k, F), (task, y) in itertools.product({k: np.concatenate(v) for k, v in feats.items()}.items(),
                                               [("bad vs good", (idx.quality == "bad").values.astype(int)),
                                                ("fruit type", pd.factorize(idx.fruit, sort=True)[0])]):
        ba = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(F, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(F[tr], y[tr])
            pred = clf.predict(F[te])
            ba.append(np.mean([(pred[y[te] == c] == c).mean() for c in np.unique(y)]))
            if task == "bad vs good":
                for f in np.unique(idx.fruit.values[te]):
                    sel = idx.fruit.values[te] == f
                    rows.append(dict(input=k, task=f"bad vs good, {f} only", fold=len(ba),
                                     ba=np.mean([(pred[sel][y[te][sel] == c] == c).mean() for c in (0, 1)])))
        rows += [dict(input=k, task=task, fold=i + 1, ba=v) for i, v in enumerate(ba)]
    pd.DataFrame(rows).to_csv(OUT / "fruit_background.csv", index=False)
    print(pd.DataFrame(rows).groupby(["task", "input"]).ba.mean().unstack().round(3).to_string(), flush=True)


def summarize():
    import abnormality_sources as S11
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ham_labels = np.concatenate([yte[sp] for sp in S1.SPLITS])
    ye = S4.load_isic("isic_test")[0]["y"].values
    Bh = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7, SEEDS)
    Be = S4._boot_ext(len(ye), ye, SEEDS)
    fams = SOURCES + ["fruit_quality", "fruit_type"]
    conds = ["imagenet"] + [f"{f}_s{t}" for f in fams for t in SEEDS]
    ham = S11._correct("ham", conds, yte)
    isic = {c: {(sp, k): np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz")[f"best|{sp}|{k}"] == ye[None]
                for sp in S1.SPLITS for k in S1.KS} for c in conds}
    tests = {"HAM10000": (ham, yte, ham_labels, Bh), "ISIC 2018 test": (isic, ye, ye, Be)}
    comps = [("fruit_quality_crop", "imagenet"), ("fruit_type_crop", "imagenet"),
             ("fruit_quality_crop", "fruit_type_crop"), ("fruit_quality", "fruit_type"),
             ("fruit_quality_crop", "fruit_quality"), ("fruit_type_crop", "fruit_type")]
    G = pd.DataFrame([dict(comparison=f"{a} - {b}", test=test, **S11._gain(Bx, C, a, b, S1.KS))
                      for a, b in comps for test, (C, _, _, Bx) in tests.items()])
    learn = pd.DataFrame([dict(source=f, seed=t, heldout_ba=json.load(open(S1.OUT / B / "ckpt" / f"{f}_s{t}.json"))
                               .get("heldout_ba")) for f in fams for t in SEEDS])
    runs = []
    for f, (test, (C, ylab, labels, _)) in itertools.product(fams, tests.items()):
        row, img, _ = S11._bad_set(C, ylab, labels, f, test)
        runs.append(dict(source=f, test=test, mean_gain=row["mean_gain"], p_better=row["p_better"],
                         p_worse_by_1pt=row["p_worse_by_1pt"], hurt=img["hurt_both"], helped=img["helped_both"]))
    bg = pd.read_csv(OUT / "fruit_background.csv")
    side = (lambda d: d.x1 - d.x0)(pd.read_csv(P.DATA / DST / "index.csv"))
    get = lambda c: G[(G.comparison == c) & (G.test == "ISIC 2018 test")].iloc[0]
    sign = lambda r: "above zero" if r.lo > 0 else "below zero" if r.hi < 0 else "spans zero"
    agree = sign(get("fruit_quality_crop - fruit_type_crop")) == sign(get("fruit_quality - fruit_type"))
    G.to_csv(OUT / "fruit_crop_gains.csv", index=False); pd.DataFrame(runs).to_csv(OUT / "fruit_crop_bad_set.csv",
                                                                                   index=False)
    L = ["FruitNet background check (experiments/good_sources/fruit_crop.py; added after the contact sheets, before any stage 11 "
         "transfer result).",
         f"Crops: the peak's region among the {int(100 * RULE)}% most-attended patches of the ImageNet DINO ViT-S CLS "
         f"attention, {int(100 * MARGIN)}% margin, square; median side {side.median():.0f} of 256 px (10-90%: {side.quantile(0.1):.0f}-{side.quantile(0.9):.0f}).",
         "", "How much the background alone predicts the labels (ImageNet DINO ViT-S CLS features, logistic regression, "
         "5-fold cross-validated balanced accuracy; chance 0.50 for bad vs good, 0.17 for fruit type):",
         bg.groupby(["task", "input"]).ba.mean().unstack().round(3).to_string(), "",
         "Held-out balanced accuracy on each source's own task (needs >= 0.75):",
         learn.pivot(index="source", columns="seed", values="heldout_ba").round(3).to_string(), "",
         "Gains in balanced-accuracy points (mean over k, 95% CI, cells positive):",
         G.assign(txt=[S11._txt(r) for _, r in G.iterrows()]).pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{a} - {b}" for a, b in comps]).to_string(), "",
         "The bad set against ImageNet-only (P(run better), P(worse by > 1 pt), % images hurt / helped in both halves):",
         pd.DataFrame(runs).round(3).to_string(index=False), "",
         "Reading fixed in advance: on ISIC, bad-vs-good minus fruit-type is "
         f"{sign(get('fruit_quality - fruit_type'))} uncropped and {sign(get('fruit_quality_crop - fruit_type_crop'))} "
         f"cropped, so the FruitNet result is {'robust' if agree else 'NOT robust'} to the background."]
    txt = "\n".join(L)
    (OUT / "fruit_crop.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["attention", "preview", "crop", "train", "features", "evaluate", "background",
                                     "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step in ("attention", "preview", "crop"):
        {"attention": attention, "preview": preview, "crop": crop}[a.step]()
    elif a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "features":
        for t in ["ham", "isic_test"]:
            S4.extract_conditions(B, t, CONDS)
    elif a.step == "evaluate":
        S4.evaluate_conditions(B, "ham", ["imagenet"] + CONDS)
        S4.external(B, ["imagenet"] + CONDS)
    else:
        {"background": background, "summarize": summarize}[a.step]()
