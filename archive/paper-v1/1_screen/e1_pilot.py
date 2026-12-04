"""The first pilot, asking whether further training on PlantVillage or Food-101 helps few-shot HAM10000 classification.

An ImageNet ResNet-50 is optionally trained on one source and then frozen. Few-shot logistic regression on its
features is scored on HAM10000, split by lesion.

Usage (from the project root):
  python archive/paper-v1/1_screen/e1_pilot.py train   --source plant
  python archive/paper-v1/1_screen/e1_pilot.py train   --source food
  python archive/paper-v1/1_screen/e1_pilot.py extract
  python archive/paper-v1/1_screen/e1_pilot.py evaluate
"""
import argparse
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the project root, for the shared code in common/
from common.paths import DATA, ROOT  # noqa: E402
from common.backbones import resnet50_imagenet  # noqa: E402
from common.data import (EVAL_TF, HAM_CLASSES, MEAN, STD, TRAIN_TF, ImageList, device, ham_table,  # noqa: E402
                         seed_all)
from common.heads import C_LR as C_L2  # noqa: E402
from common.splits import TEST_FRAC  # noqa: E402

OUT = ROOT / "pilot" / "out"

# Fixed before the run, with the same budget for every source.
N_CLASSES_SOURCE = 38
PER_CLASS = 148            # 38 * 148 = 5,624 images, ~DTD size
EPOCHS = 10
BATCH = 64
LR = 0.01
WD = 1e-4
SEED = 0
KS = [5, 20]
REPEATS = 20
C_L1 = 0.5


# ---------------------------------------------------------------- sources
def plant_items(rng):
    root = DATA / "plantvillage" / "repo" / "raw" / "segmented"
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    assert len(classes) == N_CLASSES_SOURCE, classes
    items = []
    for y, c in enumerate(classes):
        files = sorted(p for p in (root / c).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for p in rng.sample(files, PER_CLASS):
            items.append((str(p), y))
    return items, classes


def food_items(rng):
    df = pd.concat([pd.read_parquet(p) for p in sorted((DATA / "food101").glob("*.parquet"))])
    counts = df["label"].value_counts()
    eligible = sorted(counts[counts >= PER_CLASS].index.tolist())
    assert len(eligible) >= N_CLASSES_SOURCE, f"only {len(eligible)} classes with >= {PER_CLASS} images"
    chosen = sorted(rng.sample(eligible, N_CLASSES_SOURCE))
    items = []
    for y, lab in enumerate(chosen):
        rows = df[df["label"] == lab]
        for idx in rng.sample(range(len(rows)), PER_CLASS):
            items.append((rows.iloc[idx]["image"]["bytes"], y))
    return items, [int(c) for c in chosen]


# ---------------------------------------------------------------- model
FROZEN = ["conv1", "bn1", "layer1", "layer2"]


def train(source, seed=SEED, out_dir=None):
    """Seed controls the source subset, head init, data order and augmentation."""
    seed_all(seed)
    rng = random.Random(seed)
    items, classes = plant_items(rng) if source == "plant" else food_items(rng)
    print(f"{source}: {len(items)} images, {len(classes)} classes")
    dl = DataLoader(ImageList(items, TRAIN_TF), batch_size=BATCH, shuffle=True,
                    num_workers=6, drop_last=True, persistent_workers=True)

    dev = device()
    m = resnet50_imagenet()
    m.fc = nn.Linear(2048, len(classes))
    for name in FROZEN:
        for p in getattr(m, name).parameters():
            p.requires_grad = False
    m.to(dev)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=WD)
    steps = EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    lossf = nn.CrossEntropyLoss()

    log = []
    for ep in range(EPOCHS):
        m.train()
        for name in FROZEN:          # keep frozen BN statistics fixed
            getattr(m, name).eval()
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            out = m(x)
            loss = lossf(out, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
        rec = dict(epoch=ep + 1, loss=tot / n, train_acc=correct / n, sec=round(time.time() - t0))
        log.append(rec); print(rec, flush=True)

    out_dir = out_dir or OUT
    tag = source if out_dir == OUT else f"{source}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in m.state_dict().items() if not k.startswith("fc.")},
               out_dir / f"backbone_{tag}.pt")
    json.dump(dict(source=source, seed=seed, steps=steps, log=log), open(out_dir / f"train_{tag}.json", "w"), indent=1)


# ---------------------------------------------------------------- HAM10000
def ham_split(df):
    """Split by lesion so the same lesion never appears in both train and test."""
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=SEED)
    tr, te = next(gss.split(df, df["y"], groups=df["lesion_id"]))
    assert not set(df.lesion_id.iloc[tr]) & set(df.lesion_id.iloc[te])
    return tr, te


@torch.no_grad()
def extract():
    df = ham_table()
    dl = DataLoader(ImageList(list(zip(df["path"], df["y"])), EVAL_TF),
                    batch_size=128, num_workers=6)
    dev = device()
    for cond in ["imagenet", "plant", "food"]:
        path = OUT / f"feats_{cond}.npz"
        if path.exists():
            print("skip", cond); continue
        m = resnet50_imagenet()
        if cond != "imagenet":
            m.load_state_dict(torch.load(OUT / f"backbone_{cond}.pt"), strict=False)
        m.eval().to(dev)
        feats = {s: [] for s in ["s2", "s3", "s4"]}
        t0 = time.time()
        for x, _ in dl:
            x = m.maxpool(m.relu(m.bn1(m.conv1(x.to(dev)))))
            x = m.layer2(m.layer1(x)); feats["s2"].append(x.mean((2, 3)).cpu())
            x = m.layer3(x);           feats["s3"].append(x.mean((2, 3)).cpu())
            x = m.layer4(x);           feats["s4"].append(x.mean((2, 3)).cpu())
        np.savez(path, **{s: torch.cat(v).numpy() for s, v in feats.items()}, y=df["y"].values)
        print(cond, "extracted in", round(time.time() - t0), "s", flush=True)


# ---------------------------------------------------------------- evaluation
def evaluate():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = ham_table()
    tr, te = ham_split(df)
    y = df["y"].values
    F = {c: np.load(OUT / f"feats_{c}.npz") for c in ["imagenet", "plant", "food"]}

    # One fixed set of k-shot samples per (k, repeat), shared by every condition.
    rng = np.random.RandomState(SEED)
    shots = {k: [np.concatenate([rng.choice(tr[y[tr] == c], k, replace=False)
                                 for c in range(len(HAM_CLASSES))]) for _ in range(REPEATS)]
             for k in KS}

    def l2(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))

    def l1(C):
        return make_pipeline(StandardScaler(), LogisticRegression(
            penalty="l1", C=C, solver="saga", max_iter=5000))

    def feat(cond, stage):
        if "+" in cond:
            a, b = cond.split("+")
            return np.hstack([F[a][stage], F[b][stage]])
        return F[cond][stage]

    conds = [("imagenet", l2, C_L2), ("plant", l2, C_L2), ("food", l2, C_L2),
             ("imagenet+plant", l1, C_L1), ("imagenet+food", l1, C_L1), ("imagenet", l1, C_L1)]
    rows, kept = [], []
    for stage in ["s2", "s3", "s4"]:
        for k in KS:
            for cond, make, C in conds:
                if make is l1 and stage != "s4":
                    continue
                X = feat(cond, stage)
                for r, idx in enumerate(shots[k]):
                    clf = make(C).fit(X[idx], y[idx])
                    ba = balanced_accuracy_score(y[te], clf.predict(X[te]))
                    name = cond + (" (L1)" if make is l1 else "")
                    rows.append(dict(stage=stage, k=k, cond=name, rep=r, bal_acc=ba))
                    if make is l1 and "+" in cond:
                        coef = np.abs(clf[-1].coef_).max(0) > 0
                        h = coef.size // 2
                        kept.append(dict(k=k, cond=cond, rep=r, kept_imagenet=int(coef[:h].sum()),
                                         kept_source=int(coef[h:].sum())))
            print("done", stage, k, flush=True)

    # Full-data reference, on the layer4 features (s4).
    full = []
    for cond in ["imagenet", "plant", "food"]:
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=C_L2, max_iter=3000, class_weight="balanced")).fit(F[cond]["s4"][tr], y[tr])
        full.append(dict(cond=cond, bal_acc=balanced_accuracy_score(y[te], clf.predict(F[cond]["s4"][te]))))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fewshot_raw.csv", index=False)
    pd.DataFrame(kept).to_csv(OUT / "l1_kept.csv", index=False)
    pd.DataFrame(full).to_csv(OUT / "full_data.csv", index=False)
    summarize(res, pd.DataFrame(kept), pd.DataFrame(full), len(tr), len(te))


def summarize(res, kept, full, ntr, nte):
    from scipy import stats
    lines = [f"HAM10000 split by lesion: {ntr} train-pool / {nte} test images. "
             f"Chance balanced accuracy = {100 / 7:.1f}%. {REPEATS} repeats per k.\n"]
    base = res[res.cond == "imagenet"].set_index(["stage", "k", "rep"]).bal_acc
    tab = []
    for (stage, k, cond), g in res.groupby(["stage", "k", "cond"], sort=False):
        v = g.set_index(["stage", "k", "rep"]).bal_acc
        d = (v - base.loc[v.index]).values
        hw = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if cond != "imagenet" else np.nan
        tab.append(dict(stage=stage, k=k, condition=cond,
                        bal_acc=f"{100 * v.mean():.1f} ± {100 * v.std(ddof=1):.1f}",
                        gain_vs_imagenet="—" if cond == "imagenet" else
                        f"{100 * d.mean():+.1f} [{100 * (d.mean() - hw):+.1f}, {100 * (d.mean() + hw):+.1f}]"))
    t = pd.DataFrame(tab)
    lines.append("Few-shot balanced accuracy (%), mean ± SD over repeats; gain = paired difference vs "
                 "ImageNet on the same shots, with 95% CI:\n")
    lines.append(t.to_string(index=False))
    if len(kept):
        lines.append("\nL1 concat (stage 4): mean number of features kept from each half:\n")
        lines.append(kept.groupby(["k", "cond"])[["kept_imagenet", "kept_source"]].mean().round(1).to_string())
    lines.append("\nFull training pool, stage 4 (reference):\n")
    lines.append(full.assign(bal_acc=(100 * full.bal_acc).round(1)).to_string(index=False))
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "extract", "evaluate"])
    ap.add_argument("--source", choices=["plant", "food"])
    a = ap.parse_args()
    {"train": lambda: train(a.source), "extract": extract, "evaluate": evaluate}[a.step]()
