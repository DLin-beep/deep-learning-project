"""Fine-tunes DINO ViT-S on each split's whole HAM10000 training pool, the all-label ceiling for the few-shot results.

The pool is about 6,400 images, lesion-grouped, and every few-shot run draws its shots from it. Training starts from
the ImageNet network or from a healthy-vs-diseased PlantVillage network (seeds 0-2). Each run is scored on the split's
test lesions and on the held-out ISIC 2018 test set.

The recipe was fixed before any result. A new linear head sits on the CLS token. Training uses AdamW (weight decay
0.05), batch 64 and 15 epochs, with linear warm-up over the first epoch, then cosine, and gradient clipping 1. The loss
is class-weighted cross-entropy, since the metric is balanced accuracy. The augmentation is that of the few-shot
fine-tuning runs (random resized crop, scale 0.5-1, horizontal flip), plus vertical flips. The learning rate comes from
{1e-5, 3e-5, 1e-4}, chosen on split 0's validation set (mean of the ImageNet and plant_disease2_s0 starts). Test images
are never used for it.

Usage, from the project root:
  python -I experiments/fine_tuning/full_finetune.py STEP
with STEP recipe --task i (0-5), run --task i (0-19) or summarize. summarize writes outputs/abnormality_sources/full_ft.txt, which
abnormality_sources.py appends to its summary.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P       # noqa: E402
import pilot_finetune as FT   # noqa: E402
import source_screen as S1     # noqa: E402
import finetune_all as S2  # noqa: E402
import credibility_checks as S4     # noqa: E402

OUT = P.ROOT / "outputs" / "abnormality_sources" / "full_ft"
B, T, NC = "vits_dino", "ham", 7
SOURCE, SOURCE_SEEDS = "plant_disease2", [0, 1, 2]     # the source start: healthy-vs-diseased PlantVillage
INITS = ["imagenet"] + [f"{SOURCE}_s{t}" for t in SOURCE_SEEDS]
RECIPE_INITS = ["imagenet", f"{SOURCE}_s0"]
LRS = [1e-5, 3e-5, 1e-4]
EPOCHS, BATCH, WD, CLIP = 15, 64, 0.05, 1.0
RECIPE = list(itertools.product(LRS, RECIPE_INITS))
RUNS = list(itertools.product(INITS, S1.SPLITS))


def augment(imgs, bi, dev):
    """FT.augment (random resized crop, scale 0.5-1, horizontal flip), plus vertical flips."""
    x = FT.augment(imgs, bi, dev)
    flip = torch.rand(len(bi), device=dev) < 0.5
    x[flip] = x[flip].flip(-2)
    return x


def train(init, sp, lr, data, dev):
    tab, y, nc, splits, eval_images, train_images = data
    itr = splits[sp]["itr"]
    imgs = [torch.from_numpy(np.array(train_images[i])).to(dev) for i in itr]
    ys = torch.as_tensor(y[itr], dtype=torch.long)
    counts = np.bincount(y[itr], minlength=NC)
    weight = torch.tensor(len(itr) / (NC * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    m = S1.build(B, init)                       # ImageNet weights, or a source network's blocks 7-12 and norm
    m.reset_classifier(NC)
    m = m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=WD)
    per = len(itr) // BATCH
    total = EPOCHS * per
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / per if s < per else 0.5 * (1 + math.cos(math.pi * (s - per) / max(1, total - per))))
    lossf = nn.CrossEntropyLoss(weight=weight)
    torch.manual_seed(1000 + sp)
    g = torch.Generator().manual_seed(1000 + sp)
    log = []
    for ep in range(EPOCHS):
        m.train()
        perm, tot, n, t0 = torch.randperm(len(itr), generator=g), 0.0, 0, time.time()
        for s in range(per):
            bi = perm[s * BATCH:(s + 1) * BATCH]
            loss = lossf(m(augment(imgs, bi, dev)), ys[bi].to(dev))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in epoch {ep + 1}")
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP)
            opt.step(); sched.step()
            tot += loss.item() * len(bi); n += len(bi)
        log.append(dict(epoch=ep + 1, loss=tot / n, sec=round(time.time() - t0)))
        print(init, f"sp{sp}", f"lr {lr:g}", log[-1], flush=True)
    del imgs
    return m, log


def recipe(i):
    lr, init = RECIPE[i]
    path = OUT / "recipe" / f"{init}__lr{lr:g}.json"
    if path.exists():
        return
    dev = FT.gpu_setup()
    data = S2.setup(T)
    y, val = data[1], data[3][0]["val"]
    m, log = train(init, 0, lr, data, dev)
    pred = FT.predict(m, data[4], val, dev)
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(init=init, lr=lr, val_ba=100 * S1.Q.balanced_acc(pred, y[val], NC), log=log), open(path, "w"))


def chosen_lr():
    rows = [json.load(open(OUT / "recipe" / f"{init}__lr{lr:g}.json")) for lr, init in RECIPE]
    mean = pd.DataFrame(rows).groupby("lr").val_ba.mean()
    return float(mean.idxmax()), mean


def run(i):
    init, sp = RUNS[i]
    path = OUT / "runs" / f"{init}__sp{sp}.npz"
    if path.exists():
        return
    dev = FT.gpu_setup()
    lr, _ = chosen_lr()
    data = S2.setup(T)
    split = data[3][sp]
    t0 = time.time()
    m, log = train(init, sp, lr, data, dev)
    isic = S4.load_isic("isic_test")[1]
    preds = dict(val_pred=FT.predict(m, data[4], split["val"], dev), te_pred=FT.predict(m, data[4], split["te"], dev),
                 isic_pred=FT.predict(m, isic, np.arange(len(isic)), dev))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **preds, lr=lr, log=json.dumps(log), sec=time.time() - t0, device=FT.gpu_name(dev))
    os.replace(tmp, path)


def summarize():
    tab, _ = S1.load_target(T)
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, NC)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    lr, mean = chosen_lr()
    R = {(init, sp): np.load(OUT / "runs" / f"{init}__sp{sp}.npz") for init, sp in RUNS}
    ba = lambda p, yy: 100 * S1.Q.balanced_acc(p, yy, NC)
    full = {(init, test): np.mean([ba(R[init, sp]["te_pred"], yte[sp]) if test == "HAM10000"
                                   else ba(R[init, sp]["isic_pred"], ye) for sp in S1.SPLITS])
            for init in INITS for test in ["HAM10000", "ISIC 2018 test"]}
    fam = lambda f, test: full[f, test] if f == "imagenet" else np.mean([full[f"{f}_s{t}", test] for t in SOURCE_SEEDS])
    # paired gain of the PlantVillage start over the ImageNet start, with all labels
    Bh = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, NC, SOURCE_SEEDS)
    Be = S4._boot_ext(len(ye), ye, SOURCE_SEEDS)
    gains = []
    for test, Bx, key, yy in [("HAM10000", Bh, "te_pred", lambda sp: yte[sp]), ("ISIC 2018 test", Be, "isic_pred",
                                                                                   lambda sp: ye)]:
        gg, lo, hi, cells = Bx.gain(lambda t, sp: (R[f"{SOURCE}_s{t}", sp][key] == yy(sp)).astype(float)
                                    - (R["imagenet", sp][key] == yy(sp)).astype(float))
        gains.append(dict(test=test, gain=100 * gg, lo=100 * lo, hi=100 * hi,
                          cells=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    # where the few-shot results sit between the frozen ImageNet network and this ceiling (HAM10000 test lesions)
    seeds6 = S1.SEEDS + S4.EXTRA_SEEDS
    few = []
    for f in ["imagenet", SOURCE]:
        conds = ["imagenet"] if f == "imagenet" else [f"{f}_s{t}" for t in seeds6]
        for k in S1.KS:
            vals = []
            for c in conds:
                S = S2.frozen_preds(B, T, c)
                for sp in S1.SPLITS:
                    r = S2.chosen_readout(S, B, sp, k)
                    vals += [ba(p, yte[sp]) for p in S[f"{r}|{sp}|{k}|test_pred"]]
            row = dict(source=f, k=k, frozen=np.mean(vals))
            if k in S2.KS:
                rd = S2.OUT / B / T / "runs"
                row["fine_tuned"] = np.mean([ba(np.load(rd / S2.run_name(c, sp, k, d))["pred"], yte[sp])
                                             for c in conds for sp in S1.SPLITS for d in S2.DRAWS])
            few.append(row)
    F = pd.DataFrame(few).pivot(index="k", columns="source")
    ceiling = full["imagenet", "HAM10000"]
    closed = {}
    for mode in ["frozen", "fine_tuned"]:
        if (mode, "imagenet") in F.columns:
            gap = ceiling - F[mode, "imagenet"]
            closed[mode] = (100 * (F[mode, SOURCE] - F[mode, "imagenet"]) / gap).round(0)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(gains).to_csv(OUT.parent / "full_ft_gains.csv", index=False)
    F.to_csv(OUT.parent / "full_ft_fewshot.csv")
    L = ["All-label ceiling (experiments/fine_tuning/full_finetune.py): DINO ViT-S fully fine-tuned on each split's whole HAM10000 "
         f"training pool; learning rate {lr:g} (split 0 validation, mean of two starts: "
         + ", ".join(f"{k:g}: {v:.1f}" for k, v in mean.items()) + ").", "",
         "Balanced accuracy (mean over splits; PlantVillage starts also over seeds 0-2):",
         pd.DataFrame({test: {f: fam(f, test) for f in ["imagenet", SOURCE]}
                       for test in ["HAM10000", "ISIC 2018 test"]}).round(1).to_string(), "",
         "Healthy-vs-diseased PlantVillage start minus ImageNet start, all labels (points, 95% CI):",
         pd.DataFrame(gains).round(2).to_string(index=False), "",
         "Few-shot balanced accuracy on the HAM10000 test lesions (frozen: 20 draws; fine-tuned: stage 2, 3 draws):",
         F.round(1).to_string(), "",
         f"Share of the gap between the ImageNet network at k shots and the all-label ImageNet ceiling ({ceiling:.1f}) "
         "that healthy-vs-diseased PlantVillage closes (%):",
         pd.DataFrame(closed).to_string()]
    txt = "\n".join(L)
    (OUT.parent / "full_ft.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["recipe", "run", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    {"recipe": lambda: recipe(a.task), "run": lambda: run(a.task), "summarize": summarize}[a.step]()
