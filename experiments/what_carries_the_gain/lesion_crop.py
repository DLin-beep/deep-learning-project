"""Is the PlantVillage gain about finding the lesion?

The attention test (stage 7, where_it_looks.py) found that PlantVillage training moves DINO ViT-S's CLS attention
onto the lesion, and that attention on the lesion tracks few-shot accuracy across source runs. This lesion-crop test
(stage 8) checks it causally by giving every network the lesion directly. Each HAM10000 image is cropped to its
lesion (bounding box of the HAM10000 lesion segmentation of Tschandl et al., plus a 10% margin, squared, resized to
224 px). The screen's few-shot evaluation is then repeated on these crops, with the same splits, shots and readout
selection. If the gain comes from locating the lesion, it should shrink on crops, where there is nothing left to
locate.

Networks: DINO ViT-S (every condition with a checkpoint: ImageNet only, all sources and seeds, the PlantVillage
ablations), supervised ViT-S and DINO ViT-B (ImageNet only, PlantVillage and Food-101).

Steps:
  crops        lesion-cropped uint8 cache of HAM10000, in the same image order as the screen's (CPU)
  extract      features of every condition on the crops (GPU)
  evaluate     few-shot predictions on the crops (CPU)
  summarize    -> outputs/lesion_crop/summary.txt (CPU)
"""
import argparse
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
import source_screen as S1  # noqa: E402
import credibility_checks as S4  # noqa: E402

OUT = P.ROOT / "outputs" / "lesion_crop"
SEG = P.DATA / "ham10000_seg" / "HAM10000_segmentations_lesion_tschandl"
MARGIN = 0.1
T = "ham_crop"


def conditions(b):
    if b == "vits_dino":
        return S4.base_conditions(b)
    return ["imagenet"] + [f"{s}_s{t}" for s in ["plant", "food"] for t in S1.SEEDS]


BACKBONES8 = ["vits_dino", "vits_sup", "vitb_dino"]


# ---------------------------------------------------------------- data
def crop_box(mask):
    """Square box around the lesion (bounding box + MARGIN on each side), clipped to the image; (top, left, h, w)."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0, 0, H, W
    cy, cx = (ys.min() + ys.max() + 1) / 2, (xs.min() + xs.max() + 1) / 2
    side = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) * (1 + 2 * MARGIN)
    top, left = int(max(0, round(cy - side / 2))), int(max(0, round(cx - side / 2)))
    bottom, right = int(min(H, round(cy + side / 2))), int(min(W, round(cx + side / 2)))
    return top, left, bottom - top, right - left


def _crop_one(path, seg):
    """Runs in a worker process, so everything it needs is passed in."""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    mask = np.asarray(Image.open(seg / f"{Path(path).stem}_segmentation.png")) > 127
    assert mask.shape == (img.height, img.width), (path, mask.shape, img.size)
    top, left, h, w = crop_box(mask)
    x = img.crop((left, top, left + w, top + h)).resize((224, 224), Image.BILINEAR)
    return np.asarray(x).transpose(2, 0, 1), (top, left, h, w, mask.mean())


def crops():
    from joblib import Parallel, delayed
    tab, _ = S1.load_target("ham")
    d = OUT / "cache"
    d.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=S1.cpus(), batch_size=64)(delayed(_crop_one)(p, SEG) for p in tab["path"])
    arr = np.stack([r[0] for r in res]).astype(np.uint8)
    box = pd.DataFrame([r[1] for r in res], columns=["top", "left", "h", "w", "lesion_frac"])
    tab = pd.concat([tab.reset_index(drop=True), box], axis=1)
    tab.to_csv(d / f"{T}_index.csv", index=False)
    tmp = d / f"{T}_u8.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, d / f"{T}_u8.npy")
    side = np.sqrt(box.h * box.w)
    print(f"crops: {len(arr)} images; crop side median {np.median(side):.0f} px (of 450 x 600); lesion share of the "
          f"original image: median {box.lesion_frac.median():.2f}", flush=True)


def load_crops():
    return pd.read_csv(OUT / "cache" / f"{T}_index.csv"), np.load(OUT / "cache" / f"{T}_u8.npy", mmap_mode="r")


# ---------------------------------------------------------------- features and predictions
@torch.no_grad()
def extract():
    dev = P.device()
    tab, images = load_crops()
    for b in BACKBONES8:
        d = OUT / b / T
        d.mkdir(parents=True, exist_ok=True)
        mean, std = S1.norm_stats(b)
        mean = torch.tensor(mean).view(1, 3, 1, 1).to(dev); std = torch.tensor(std).view(1, 3, 1, 1).to(dev)
        for cond in conditions(b):
            path = d / f"feats_{cond}.npz"
            if path.exists():
                continue
            t0 = time.time()
            m = S1.build(b, cond).eval().to(dev)
            feats = {}
            for s in range(0, len(tab), 256):
                x = torch.from_numpy(np.array(images[s:s + 256])).to(dev).float().div_(255)
                for k, v in S1.stage_features(b, m, (x - mean) / std).items():
                    feats.setdefault(k, []).append(v.cpu().numpy().astype(np.float16))
            tmp = d / f"feats_{cond}.tmp.npz"
            np.savez(tmp, **{k: np.concatenate(v) for k, v in feats.items()}, y=tab["y"].values)
            os.replace(tmp, path)
            print(f"{b} {cond}: {time.time() - t0:.0f}s", flush=True)
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()


def evaluate():
    """The screen's few-shot evaluation on the crops, with HAM10000's splits and shots (same image order)."""
    from joblib import Parallel, delayed
    tab, _ = S1.load_target("ham")
    crop_tab, _ = load_crops()
    assert (crop_tab["path"].values == tab["path"].values).all()
    y, g, nc = tab["y"].values, tab["group"].values, 7
    splits = S1.make_splits(y, g, nc)
    jobs = [(b, c, r) for b in BACKBONES8 for c in conditions(b) for r in S1.readouts(b)
            if not (OUT / b / T / f"preds_{c}.npz").exists()]
    print(f"crops: {len(jobs)} jobs on {S1.cpus()} cpus", flush=True)
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(S1._eval_job)(OUT / b / T / f"feats_{c}.npz", b, c, r, splits, y, nc, S1.KS) for b, c, r in jobs)
    per = {}
    for (b, c, r), (_, res) in zip(jobs, out):
        per.setdefault((b, c), {}).update(res)
    for (b, c), res in per.items():
        for sp in S1.SPLITS:
            res[f"split|{sp}|te"] = splits[sp]["te"]
        tmp = OUT / b / T / f"preds_{c}.tmp.npz"
        np.savez_compressed(tmp, **res)
        os.replace(tmp, OUT / b / T / f"preds_{c}.npz")


# ---------------------------------------------------------------- summary
def summarize():
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    rows, acc = [], []
    for b in BACKBONES8:
        conds = [c for c in conditions(b) if (OUT / b / T / f"preds_{c}.npz").exists()
                 and (S1.OUT / b / "ham" / f"preds_{c}.npz").exists()]
        if "imagenet" not in conds:
            continue
        S = {("full", c): np.load(S1.OUT / b / "ham" / f"preds_{c}.npz") for c in conds}
        S.update({("crop", c): np.load(OUT / b / T / f"preds_{c}.npz") for c in conds})
        te = {sp: S["full", "imagenet"][f"split|{sp}|te"] for sp in S1.SPLITS}
        assert all((S["crop", "imagenet"][f"split|{sp}|te"] == te[sp]).all() for sp in S1.SPLITS)
        yte = {sp: y[te[sp]] for sp in S1.SPLITS}
        gidx = {sp: pd.factorize(g[te[sp]])[0] for sp in S1.SPLITS}
        boots = {}
        memo = {}

        def boot(sd):
            if tuple(sd) not in boots:
                boots[tuple(sd)] = S4.BootS(yte, gidx, 7, sd)
            return boots[tuple(sd)]

        def cb(img, c, sp):
            """Per-test-image accuracy, mean over k and draws, at the readout chosen on validation."""
            if (img, c, sp) not in memo:
                P_ = S[img, c]
                memo[img, c, sp] = np.mean([(P_[f"{max(S1.readouts(b), key=lambda r: P_[f'{r}|{sp}|{k}|val_ba'].mean())}|{sp}|{k}|test_pred"]
                                             == yte[sp][None]).mean(0) for k in S1.KS], 0)
            return memo[img, c, sp]

        fams = sorted({S1.family(c) for c in conds} - {"imagenet"}, key=lambda f: S1.SOURCES.index(f))
        seeds = {f: sorted(int(c.rsplit("_s", 1)[1]) for c in conds if S1.family(c) == f) for f in fams}
        for img in ["full", "crop"]:
            for f in ["imagenet"] + fams:
                cs = ["imagenet"] if f == "imagenet" else [f"{f}_s{t}" for t in seeds[f]]
                acc.append(dict(backbone=b, images=img, family=f, ba=100 * np.mean(
                    [boot(S1.SEEDS).ba(cb(img, c, sp), sp) for c in cs for sp in S1.SPLITS])))
        for f in fams:
            sd = seeds[f]
            if len(sd) < 2:
                continue
            for what, diff in [
                    ("full", lambda t_, sp: cb("full", f"{f}_s{t_}", sp) - cb("full", "imagenet", sp)),
                    ("crop", lambda t_, sp: cb("crop", f"{f}_s{t_}", sp) - cb("crop", "imagenet", sp)),
                    ("crop - full", lambda t_, sp: (cb("crop", f"{f}_s{t_}", sp) - cb("crop", "imagenet", sp))
                     - (cb("full", f"{f}_s{t_}", sp) - cb("full", "imagenet", sp)))]:
                gg, lo, hi, cells = boot(sd).gain(diff)
                rows.append(dict(backbone=b, source=f, seeds=len(sd), images=what, gain=100 * gg, lo=100 * lo,
                                 hi=100 * hi, cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
        print("summarized", b, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    g_, a_ = pd.DataFrame(rows), pd.DataFrame(acc)
    g_.to_csv(OUT / "gains.csv", index=False); a_.to_csv(OUT / "accuracy.csv", index=False)
    crop_tab, _ = load_crops()
    side = np.sqrt(crop_tab.h * crop_tab.w)
    L = ["Leaves to Lesions -- stage 8: few-shot HAM10000 on lesion crops (HAM10000 lesion segmentations; bounding "
         f"box + {int(100 * MARGIN)}% margin, squared, 224 px; median crop side {np.median(side):.0f} px of the "
         "450 x 600 originals).", "",
         "Source minus ImageNet, full images (stage 1) vs lesion crops, and the change (crop minus full; paired over "
         "seeds, splits, shots and test lesions); points, mean over k = 5/20/50, 95% CI, cells positive:\n"]
    if not g_.empty:
        g_ = g_.assign(txt=[f"{r.gain:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] {r.cells_pos}" for r in g_.itertuples()])
        L.append(g_.pivot_table(index=["backbone", "source", "seeds"], columns="images", values="txt", aggfunc="first")
                 [["full", "crop", "crop - full"]].to_string())
        L.append("\nBalanced accuracy (%), mean over seeds, splits and k:\n")
        L.append(a_.pivot_table(index=["backbone", "family"], columns="images", values="ba")[["full", "crop"]]
                 .round(1).to_string())
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["crops", "extract", "evaluate", "summarize"])
    a = ap.parse_args()
    {"crops": crops, "extract": extract, "evaluate": evaluate, "summarize": summarize}[a.step]()
