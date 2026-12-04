"""Is self-supervision on an organ's own unlabeled images a general few-label recipe, beyond skin?

The tests and decision rules were fixed before any run. DINO ViT-S with 6 seeds,
and the unlabeled-skin recipe of e8_unlabeled_skin.py for 4,200 steps (the 5x budget of
e8_longer_self_supervision.py), on four other organs:
  {organ}_dino           DINO's self-supervised loss on the organ's pool of unlabeled images
  {organ}_dino_defects   the same, plus spotting synthetic defects (5_good_sources/e5_synthetic_defects.py) on
                         images from the same pool
An organ's pool is every image of that organ whose group is in no split's test set (at most 10,015, a seeded draw).

Steps (SLURM jobs in longleaf/8_unlabeled_images/other_organs/):
  prepare            each organ's pool, cached at 256 px, with a sheet of clean and defective examples (CPU)
  smoke              a few steps of each arm on each organ, nothing saved (GPU)
  train --task i     one organ, arm and seed (GPU; i in 0-47)
  features --task i  the new networks and the unlabeled-skin networks on one organ's target (GPU; i in 0-3)
  evaluate --task i  few-shot correctness on one organ's target (CPU; i in 0-3)
  summarize          -> pilot/out_s36/summary.txt (CPU)
"""
import argparse
import itertools
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402
import e8_unlabeled_skin as S26    # noqa: E402
import e6_other_organs_stronger_networks as S27    # noqa: E402
import e6_referable_retinopathy as S32    # noqa: E402
import e5_synthetic_defects as S34    # noqa: E402
from common.data import cache_images as _cache_images  # noqa: E402

OUT = P.ROOT / "pilot" / "out_s36"
SEEDS = S22.SEEDS
B = "vits_dino"
STEPS = 5 * S26.STEPS                          # 4,200, the longer budget that did best on PAD-UFES-20 and HIBA
POOL_MAX = 10015                               # HAM10000's size, the unlabeled-skin pool
MIN_EPOCH = 32 * S1.BATCH                      # small pools are cycled within an epoch, so loaders rarely restart
ORGANS = {"ddr": ("Retina (DDR grades)", [5, 20, 50]), "cxr": ("Chest X-rays", [5, 20, 50]),
          "hyperkvasir6": ("Endoscopy", [5, 20]), "busi_curated": ("Breast ultrasound", [5, 20])}
GRAY = {"cxr", "busi_curated"}
ARMS = ["dino", "dino_defects"]
RUNS = [(t, a, s) for s in SEEDS for t in ORGANS for a in ARMS]
LABELS = {"imagenet": "ImageNet only", "plant_disease2": "Plants, healthy vs diseased (840 steps)",
          "skin_x5": "Unlabeled skin, DINO (4,200 steps)", "dino": "In-domain DINO (4,200 steps)",
          "dino_defects": "In-domain DINO + synthetic defects"}
COMPARE = [("dino", "imagenet"),                      # D1
           ("dino_defects", "dino"),                  # D2
           ("dino", "skin_x5"),                       # D3
           ("dino_defects", "imagenet"), ("dino", "plant_disease2"), ("plant_disease2", "imagenet"),
           ("skin_x5", "imagenet")]


def key(t, f):
    return B, f"{t}_{f}" if f in ARMS else f


def nets(t):
    return {B: [key(t, f)[1] for f in LABELS]}


def cache_path(t):
    return OUT / "cache" / f"{t}_pool_u8_256.npy"


# ---------------------------------------------------------------- the pools
def pool_table(t):
    """The organ's pool, every image whose group is in no split's test set.

    kind is 'target' (a target image) or 'other' (an image of the organ outside the target). At most POOL_MAX images
    are drawn at random (seed 0)."""
    tab = S27.index(t)
    y, g = tab.y.values, tab.group.values
    S1.KS = ORGANS[t][1]                              # make_splits draws shots for these k
    splits = S1.make_splits(y, g, int(y.max()) + 1)
    test = pd.unique(np.concatenate([g[splits[sp]["te"]] for sp in S1.SPLITS]))
    rows = [(p, "target") for p in tab.path[~tab.group.isin(test)]]
    if t == "ddr":                                    # DDR's ungradable images (grade 5)
        for split in ["train", "valid", "test"]:
            for line in open(S1.DATA / "ddr" / "DR_grading" / f"{split}.txt"):
                name, grade = line.split()
                if int(grade) == 5:
                    rows.append((str(S1.DATA / "ddr" / "DR_grading" / split / name), "other"))
    elif t == "cxr":                                  # every downloaded image of a patient never in a test set
        d = pd.read_csv(S1.DATA / "cxr" / "Data_Entry_2017_v2020.csv")
        d = d[d["Image Index"].isin(set(os.listdir(S1.DATA / "cxr" / "images"))) & ~d["Patient ID"].isin(test)]
        target = {Path(p).name for p in tab.path}
        rows = [(str(S1.DATA / "cxr" / "images" / f), "target" if f in target else "other")
                for f in sorted(d["Image Index"])]
    elif t == "hyperkvasir6":                         # HyperKvasir's labeled images of other findings
        target = {Path(p).parts[-2:] for p in tab.path}
        rows += [(str(p), "other") for p in sorted((S1.DATA / "hyperkvasir6" / "raw").rglob("*.jpg"))
                 if p.parts[-2:] not in target]
    pool = pd.DataFrame(rows, columns=["path", "kind"])
    if len(pool) > POOL_MAX:
        pool = pool.iloc[np.sort(np.random.RandomState(0).choice(len(pool), POOL_MAX, replace=False))]
    return pool.reset_index(drop=True), len(test), tab.group.nunique()


def defect(img, rng, gray):
    """One synthetic defect, as in e5_synthetic_defects.py. A grayscale organ's images stay grayscale."""
    out = S34.abnormal(img, rng)
    return out.convert("L").convert("RGB") if gray else out


def sheet(t, n=8, s=128):
    """Eight pool images, clean (top row) and with a defect (bottom row)."""
    m = np.load(cache_path(t), mmap_mode="r")
    rng = random.Random(0)
    out = Image.new("RGB", (n * s, 2 * s), "white")
    for i, j in enumerate(rng.sample(range(len(m)), min(n, len(m)))):
        img = Image.fromarray(np.ascontiguousarray(m[j].transpose(1, 2, 0)))
        img = img.convert("L").convert("RGB") if t in GRAY else img
        out.paste(img.resize((s, s)), (i * s, 0))
        out.paste(defect(img, rng, t in GRAY).resize((s, s)), (i * s, s))
    out.save(OUT / f"defects_{t}.png")


class Pool:
    """An organ's pool (256 px cache) as DINO's multi-crop views.

    With defects=True it gives clean and defective images, half each, with their label (1 = defect), and draws a new
    defect at every visit."""
    def __init__(self, t, defects=False):
        self.path, self.defects, self.gray, self.images = cache_path(t), defects, t in GRAY, None
        self.n = len(np.load(self.path, mmap_mode="r"))
        self.tf = P.TRAIN_TF if defects else S26.MultiCrop()

    def __len__(self):
        return max(self.n, MIN_EPOCH)

    def __getitem__(self, i):
        if self.images is None:                       # opened in each worker
            self.images = np.load(self.path, mmap_mode="r")
        img = Image.fromarray(np.ascontiguousarray(self.images[i % self.n].transpose(1, 2, 0)))
        if not self.defects:
            return self.tf(img)
        if self.gray:
            img = img.convert("L").convert("RGB")
        y = int(random.random() < 0.5)               # the loader seeds Python's random in each worker
        return self.tf(defect(img, random.Random(random.getrandbits(64)), self.gray) if y else img), y


# ---------------------------------------------------------------- training
def run(t, arm, seed, steps=STEPS, save=True):
    return S26.train_ssl(f"{t}_{arm}", seed, steps=steps, save=save, images=Pool(t),
                         extra=Pool(t, defects=True) if arm == "dino_defects" else None)


def smoke():
    """Six steps of each arm on each organ on a GPU, nothing saved, to check memory and that the losses are finite."""
    import torch
    for t, arm in itertools.product(ORGANS, ARMS):
        log = run(t, arm, 0, steps=6, save=False)
        print(t, arm, log[-1], f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        assert all(np.isfinite(r["loss"]) for r in log)


# ---------------------------------------------------------------- evaluation
def features(task):
    t = list(ORGANS)[task]
    S4.extract_conditions(B, t, [f"{t}_{a}_s{s}" for a in ARMS for s in SEEDS] + [f"skin_x5_s{s}" for s in SEEDS])


def evaluate(task):
    t = list(ORGANS)[task]
    tab = S27.index(t)
    S22.NETS = nets(t)                               # S22.conds reads the networks from here
    S32.correctness(lambda b, c: S4.target_dir(b, t) / f"feats_{c}.npz", tab.y.values, tab.group.values, S22.NETS,
                    int(tab.y.max()) + 1, ORGANS[t][1], OUT / f"correct_{t}.npz")


def summarize():
    rows, levels, ssl, pools = [], [], [], []
    for t, (organ, ks) in ORGANS.items():
        S22.NETS = nets(t)
        names = {key(t, f): LABELS[f] for f in LABELS}
        lv, gn = S32.score_npz(OUT / f"correct_{t}.npz", S22.NETS, names,
                               [(key(t, a), key(t, b)) for a, b in COMPARE], ks)
        levels += [dict(organ=organ, network=names[x], ba=v) for x, v in lv.items()]
        rows += [dict(organ=organ, comparison=f"{LABELS[a]} - {LABELS[b]}", **g)
                 for (a, b), g in zip(COMPARE, gn.values())]
        pool = pd.read_csv(OUT / "cache" / f"{t}_pool.csv")
        pools.append(dict(organ=organ, target=int((pool.kind == "target").sum()),
                          other=int((pool.kind == "other").sum()), total=len(pool)))
        for arm, seed in itertools.product(ARMS, SEEDS):
            j = json.load(open(S1.OUT / B / "ckpt" / f"{t}_{arm}_s{seed}.json"))
            last = j["log"][-1]                      # S26.train_ssl logs the added task's accuracy as plant_acc
            ssl.append(dict(organ=organ, network=LABELS[arm], seed=seed, collapsed=j["collapsed"],
                            loss_ssl=last["loss_ssl"], entropy_ratio=last["entropy_ratio"],
                            top_prototype=last["top_prototype"], defect_acc=last["plant_acc"]))
    gains, levels, ssl, pools = (pd.DataFrame(x) for x in (rows, levels, ssl, pools))
    n = [int((gains[gains.comparison == f"{LABELS[a]} - {LABELS[b]}"].lo > 0).sum()) for a, b in COMPARE[:3]]
    rules = pd.DataFrame([dict(rule=f"D{i + 1}", test=s, organs=f"{c}/4", holds=c >= 3) for i, (s, c) in enumerate(zip(
        ["in-domain DINO beats ImageNet only", "in-domain DINO + synthetic defects beats in-domain DINO",
         "in-domain DINO beats DINO on unlabeled skin"], n))])
    d1, d2, d3 = rules.holds
    reading = (("Self-supervision on an organ's own unlabeled images is a general few-label recipe, not a skin "
                "finding; " + ("the gain comes from the organ's own images, not from more self-supervision on any "
                               "medical images." if d3 else "more self-supervision helps whatever the medical images, "
                               "so the organ matters less than expected.")) if d1 else
               "The gain from unlabeled skin does not carry to other organs.")
    reading += (" Spotting synthetic defects adds to in-domain self-supervision across organs." if d2 else
                " Spotting synthetic defects adds nothing to in-domain self-supervision.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules), ("self_supervision", ssl),
                     ("pools", pools)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    gains["txt"] = [S32.txt(r) for r in gains.to_dict("records")]
    organs = [v[0] for v in ORGANS.values()]
    agg = dict(loss_ssl="mean", entropy_ratio="mean", top_prototype="mean", defect_acc="mean", collapsed="sum")
    L = ["Leaves to Lesions -- self-supervision on each organ's own unlabeled images (DINO ViT-S, 4,200 steps; tests "
         "fixed in pilot/8_unlabeled_images/plan_other_organs.md before any run). No pool contains a test image.", "",
         "Unlabeled pools (target = target images never in a test set; other = the organ's images outside the "
         "target):\n", pools.set_index("organ").to_string(), "",
         "Balanced accuracy (%), mean over k (DDR and ChestX-ray14 k = 5/20/50; HyperKvasir and BUSI k = 5/20):\n",
         levels.pivot(index="network", columns="organ", values="ba").reindex(list(LABELS.values()))[organs]
         .round(1).to_string(), "",
         "Self-supervision at the end of each run (mean over seeds; collapsed runs counted; defect accuracy over the "
         "last 84 batches):\n", ssl.groupby(["organ", "network"]).agg(agg).round(4).to_string(), "",
         "Paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="organ", values="txt")
         .reindex([f"{LABELS[a]} - {LABELS[b]}" for a, b in COMPARE])[organs].to_string(), "",
         "Pre-registered predictions:\n", rules.set_index("rule").to_string(), "", "Reading: " + reading]
    (OUT / "summary.txt").write_text("\n".join(L))
    print("\n".join(L))


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
def prepare():
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    for t in ORGANS:
        pool, n_test, n_groups = pool_table(t)
        pool.to_csv(OUT / "cache" / f"{t}_pool.csv", index=False)
        _cache_images(list(zip(pool.path, [0] * len(pool))), cache_path(t), 128, 256, workers=S1.cpus())
        sheet(t)
        print(f"{t}: pool of {len(pool)} images ({pool.kind.value_counts().to_dict()}); {n_test} of the target's "
              f"{n_groups} groups are in some split's test set and are left out", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "smoke", "train", "features", "evaluate", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        run(*RUNS[a.task])
    elif a.step in ("features", "evaluate"):
        {"features": features, "evaluate": evaluate}[a.step](a.task)
    else:
        {"prepare": prepare, "smoke": smoke, "summarize": summarize}[a.step]()
