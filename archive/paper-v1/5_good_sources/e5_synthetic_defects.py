"""Can the "is something wrong" task be manufactured from synthetic defects?

The tests and decision rules were fixed before any run. DINO ViT-S, trained as in
e1_screen.py, 6 seeds. Labels are normal vs abnormal, half each, on Food-101 photos, procedural dead-leaves images, or
unlabeled HAM10000 images.
Steps (SLURM jobs in longleaf/5_good_sources/synthetic_defects/):
  prepare            generate the three image sets once (seed 0) (CPU)
  train --task i     one synthetic source, one seed (GPU; i in 0-17)
  features --task i  the networks on one test set (GPU; i in 0-7)
  evaluate --task i  0: few-shot on HAM10000 and external ISIC; 1-6: correctness on one other test set (CPU)
  summarize          -> pilot/out_s34/summary.txt (CPU)
"""
import argparse
import io
import itertools
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402
import e3_label_swaps_dinov2 as S28    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s34"
SEEDS = S22.SEEDS
B = "vits_dino"
SYN = ["synth_food", "synth_noise", "synth_skin"]
RUNS = list(itertools.product(SYN, SEEDS))
TARGETS = ["ham", "isic_test", "pad_ufes20", "hiba_derm", "bcn20000", "mvtec_ad", "oxford_pets", "plantdoc"]
OTHER = TARGETS[2:]
S28.LABEL.update({"bcn20000": "BCN20000", "mvtec_ad": "MVTec AD", "oxford_pets": "Oxford Pets", "plantdoc": "PlantDoc"})
NETS = {B: ["imagenet", "plant_disease2", "food", "skin"] + SYN}
NAMES = {(B, "imagenet"): "ImageNet only", (B, "plant_disease2"): "Plants, healthy vs diseased", (B, "food"): "Food-101",
         (B, "skin"): "Unlabeled skin, DINO (840 steps)", (B, "synth_food"): "Synthetic defects, Food-101 photos",
         (B, "synth_noise"): "Synthetic defects, procedural images", (B, "synth_skin"): "Synthetic defects, unlabeled skin"}
COMPS = [((B, "synth_food"), (B, "food")),                  # rule S1
         ((B, "synth_noise"), (B, "imagenet")),             # rule S2
         ((B, "synth_skin"), (B, "skin")),                  # rule S3
         ((B, "synth_food"), (B, "imagenet")),
         ((B, "synth_skin"), (B, "imagenet")),
         ((B, "plant_disease2"), (B, "imagenet")),
         ((B, "food"), (B, "imagenet")),
         ((B, "skin"), (B, "imagenet")),
         ((B, "plant_disease2"), (B, "synth_food"))]
SYN_DIR = P.DATA / "synth"


# ---------------------------------------------------------------- the synthetic images
def dead_leaves(rng, size=256):
    """Random overlapping shapes and colours (the 'dead leaves' model of Baradad et al. 2021)."""
    img = Image.new("RGB", (size, size), tuple(rng.randint(0, 255) for _ in range(3)))
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(40, 120)):
        r = size * rng.uniform(0.02, 0.25)
        x, y = rng.uniform(-r, size + r), rng.uniform(-r, size + r)
        col = tuple(rng.randint(0, 255) for _ in range(3))
        sx, sy = rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.5)
        (d.ellipse if rng.random() < 0.5 else d.rectangle)([x - r * sx, y - r * sy, x + r * sx, y + r * sy], fill=col)
    return img


def abnormal(img, rng):
    """One of three defects covering 2-15% of the image, placed in its central 80%."""
    W, H = img.size
    area, aspect = rng.uniform(0.02, 0.15) * W * H, rng.uniform(0.5, 2.0)
    w = int(min(0.8 * W, (area * aspect) ** 0.5))
    h = int(min(0.8 * H, area / max(w, 1)))
    x0 = int(rng.uniform(0.1 * W, 0.9 * W - w))
    y0 = int(rng.uniform(0.1 * H, 0.9 * H - h))
    box = (x0, y0, x0 + w, y0 + h)
    kind = rng.choice(["cutpaste", "blotch", "texture"])
    if kind == "cutpaste":
        sx, sy = rng.randint(0, W - w), rng.randint(0, H - h)
        patch = img.crop((sx, sy, sx + w, sy + h))
        patch = ImageEnhance.Contrast(ImageEnhance.Brightness(patch).enhance(rng.uniform(0.7, 1.3))).enhance(
            rng.uniform(0.7, 1.3))
        patch = patch.convert("RGBA").rotate(rng.uniform(-45, 45))
        out = img.copy()
        out.paste(patch, box[:2], patch)
        return out
    mask = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(mask)
    if kind == "blotch":
        for _ in range(rng.randint(3, 6)):
            ex, ey = rng.uniform(box[0], box[2]), rng.uniform(box[1], box[3])
            rx, ry = rng.uniform(0.2, 0.5) * w, rng.uniform(0.2, 0.5) * h
            dm.ellipse([ex - rx, ey - ry, ex + rx, ey + ry], fill=int(255 * rng.uniform(0.6, 0.9)))
        col = (rng.randint(20, 100), rng.randint(10, 70), rng.randint(0, 50))
        return Image.composite(Image.new("RGB", (W, H), col), img, mask.filter(ImageFilter.GaussianBlur(2)))
    dm.ellipse(box, fill=255)
    if rng.random() < 0.5:
        alt = img.filter(ImageFilter.GaussianBlur(rng.uniform(3, 8)))
    else:
        a = np.asarray(img).astype(np.float32)
        a += np.random.RandomState(rng.randint(0, 2 ** 31 - 1)).normal(0, rng.uniform(20, 50), a.shape)
        alt = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return Image.composite(alt, img, mask)


def _make(args):
    source, i, base, label = args
    rng = random.Random(f"{source}-{i}")
    if base is None:
        img = dead_leaves(rng)
    else:                                            # Food-101 items are image bytes, HAM10000 items paths
        img = Image.open(io.BytesIO(base) if isinstance(base, bytes) else base).convert("RGB")
    if label:
        img = abnormal(img, rng)
    path = SYN_DIR / source / f"{i:05d}.jpg"
    img.save(path, quality=95)
    return str(path)


def prepare():
    for source in SYN:
        rng = random.Random(0)
        if source == "synth_food":
            bases = [p for p, _ in _source_items("food", random.Random(0))[0]]
        elif source == "synth_skin":
            bases = list(P.ham_table().path)
            rng.shuffle(bases)
            bases = bases[:S1.N_SOURCE]
        else:
            bases = [None] * S1.N_SOURCE
        labels = [1] * (len(bases) // 2) + [0] * (len(bases) - len(bases) // 2)
        rng.shuffle(labels)
        (SYN_DIR / source).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(S1.cpus()) as pool:
            paths = list(pool.map(_make, [(source, i, b, l) for i, (b, l) in enumerate(zip(bases, labels))],
                                  chunksize=64))
        pd.DataFrame(dict(path=paths, y=labels)).to_csv(SYN_DIR / f"{source}.csv", index=False)
        print(f"{source}: {len(paths)} images, {sum(labels)} with a defect", flush=True)


_source_items = S1.source_items


def source_items(source, rng, n_total=None):
    if source not in SYN:
        return _source_items(source, rng, n_total)
    m = pd.read_csv(SYN_DIR / f"{source}.csv")
    return list(zip(m.path, m.y.astype(int))), ["normal", "abnormal"]


S1.source_items = source_items                       # the training loop of e1_screen.py looks it up at call time


# ---------------------------------------------------------------- evaluation
def features(task):
    S4.extract_conditions(B, TARGETS[task], S22.conds(B))


def evaluate(task):
    if task == 0:
        new = [f"{s}_s{t}" for s in SYN for t in SEEDS]
        S4.evaluate_conditions(B, "ham", new)
        S4.external(B, new)
    else:
        S22.SKIN_TESTS = [OTHER[task - 1]]
        S22.skin()


def summarize():
    S22.SKIN_TESTS = OTHER
    order, levels, gains, get = S28.score(NETS, NAMES, COMPS, OUT)
    s1, s2, s3 = (bool(get(*c).lo > 0) for c in COMPS[:3])
    rules = pd.DataFrame([dict(rule="S1", test="synthetic defects on Food-101 photos beat Food-101's dish labels", holds=s1),
                          dict(rule="S2", test="synthetic defects on procedural images beat ImageNet only", holds=s2),
                          dict(rule="S3", test="synthetic defects on unlabeled skin beat DINO on unlabeled skin (840 steps)",
                               holds=s3)])
    plant = get((B, "plant_disease2"), (B, "imagenet")).gain
    rec = {s: get((B, s), (B, "imagenet")).gain / plant
           for s in ("synth_food", "synth_skin")} | {"synth_noise": get(*COMPS[1]).gain / plant}
    reading = ("The abnormality task can be manufactured from any images, even procedural ones." if s1 and s2 else
               "It can be manufactured, but needs natural images." if s1 else
               "The real disease task matters; synthetic defects are not a substitute.")
    reading += (" On unlabeled skin, adding the task beats plain self-supervision at the same budget." if s3 else "")
    reading += " Share of the healthy-vs-diseased plant gain on ISIC: " + ", ".join(
        f"{NAMES[B, s]} {100 * v:.0f}%" for s, v in rec.items()) + "."
    S28.report(OUT, "Leaves to Lesions -- synthetic abnormality sources (DINO ViT-S; tests fixed in "
               "pilot/5_good_sources/plan_synthetic_defects.md before any run). HAM10000 is not used for the skin-image sources' predictions.",
               order, levels, gains, NAMES, COMPS, rules, reading)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "features", "evaluate", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    S22.NETS, S22.OUT = NETS, OUT
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step in ("prepare", "summarize"):
        {"prepare": prepare, "summarize": summarize}[a.step]()
    else:
        {"features": features, "evaluate": evaluate}[a.step](a.task)
