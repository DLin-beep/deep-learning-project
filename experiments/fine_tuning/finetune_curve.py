"""With few labels, does fully fine-tuning DINO ViT-S from a PlantVillage start beat an ImageNet start?

The tests were fixed before
any run. The recipe is full_finetune.py's, on 20 or 100 labelled images per class of each split's HAM10000 training
pool. Both starts get the same images, and rarer classes give all they have. Training lasts 15 epochs but at least 300
steps, with warm-up over the first tenth. The learning rate comes from {1e-5, 3e-5, 1e-4}, chosen per budget on split
0's validation set (mean of the ImageNet and plant_disease2_s0 starts). The PlantVillage start is the
healthy-vs-diseased network (plant_disease2, seeds 0-2). The all-label point comes from full_finetune.py's runs.

Usage, from the project root:
  python -I experiments/fine_tuning/finetune_curve.py STEP
with STEP recipe --task i (0-11), run --task i (0-39) or summarize (-> outputs/disease_directions/ft_curve.txt).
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
import full_finetune as F     # noqa: E402

OUT = P.ROOT / "outputs" / "disease_directions" / "ft_curve"
B, T, NC = F.B, F.T, F.NC
BUDGETS, MIN_STEPS = [20, 100], 300
RECIPE = list(itertools.product(BUDGETS, F.LRS, F.RECIPE_INITS))
RUNS = list(itertools.product(BUDGETS, F.INITS, S1.SPLITS))


def subset(y, itr, budget, sp):
    """budget labelled images per class from a split's training pool (all of a rarer class), the same for every start."""
    rng = np.random.RandomState(2000 + sp)
    return np.sort(np.concatenate([rng.choice(itr[y[itr] == c], min(budget, int((y[itr] == c).sum())), replace=False)
                                   for c in range(NC)]))


def train(init, idx, lr, data, dev, seed):
    _, y, _, _, _, train_images = data
    imgs = [torch.from_numpy(np.array(train_images[i])).to(dev) for i in idx]
    ys = torch.as_tensor(y[idx], dtype=torch.long)
    weight = torch.tensor(len(idx) / (NC * np.maximum(np.bincount(y[idx], minlength=NC), 1)), dtype=torch.float32,
                          device=dev)
    m = S1.build(B, init)
    m.reset_classifier(NC)
    m = m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=F.WD)
    per = max(1, len(idx) // F.BATCH)
    total = max(F.EPOCHS * per, MIN_STEPS)
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    lossf = nn.CrossEntropyLoss(weight=weight)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    step, losses = 0, []
    while step < total:
        m.train()
        perm = torch.randperm(len(idx), generator=g)
        for s in range(per):
            if step == total:
                break
            bi = perm[s * F.BATCH:(s + 1) * F.BATCH]
            loss = lossf(m(F.augment(imgs, bi, dev)), ys[bi].to(dev))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), F.CLIP)
            opt.step(); sched.step()
            losses.append(loss.item()); step += 1
    print(init, f"{len(idx)} images, {total} steps, lr {lr:g}, last loss {np.mean(losses[-per:]):.3f}", flush=True)
    del imgs
    return m


def recipe(i):
    budget, lr, init = RECIPE[i]
    path = OUT / "recipe" / f"{budget}__{init}__lr{lr:g}.json"
    if path.exists():
        return
    dev = FT.gpu_setup()
    data = S2.setup(T)
    y, split = data[1], data[3][0]
    m = train(init, subset(y, split["itr"], budget, 0), lr, data, dev, 1000)
    pred = FT.predict(m, data[4], split["val"], dev)
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(budget=budget, init=init, lr=lr, val_ba=100 * S1.Q.balanced_acc(pred, y[split["val"]], NC)),
              open(path, "w"))


def chosen_lr(budget):
    rows = [json.load(open(OUT / "recipe" / f"{b}__{init}__lr{lr:g}.json")) for b, lr, init in RECIPE if b == budget]
    return float(pd.DataFrame(rows).groupby("lr").val_ba.mean().idxmax())


def run(i):
    budget, init, sp = RUNS[i]
    path = OUT / "runs" / f"{budget}__{init}__sp{sp}.npz"
    if path.exists():
        return
    dev = FT.gpu_setup()
    data = S2.setup(T)
    split, lr = data[3][sp], chosen_lr(budget)
    t0 = time.time()
    m = train(init, subset(data[1], split["itr"], budget, sp), lr, data, dev, 1000 + sp)
    isic = S4.load_isic("isic_test")[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, te_pred=FT.predict(m, data[4], split["te"], dev), isic_pred=FT.predict(m, isic, np.arange(len(isic)),
                                                                                          dev),
             lr=lr, sec=time.time() - t0)
    os.replace(tmp, path)


def summarize():
    tab, _ = S1.load_target(T)
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, NC)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    Bh = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, NC, F.SOURCE_SEEDS)
    Be = S4._boot_ext(len(ye), ye, F.SOURCE_SEEDS)
    ba = lambda p, yy: 100 * S1.Q.balanced_acc(p, yy, NC)
    rows = []
    for budget in BUDGETS + ["all"]:
        load = (lambda init, sp: np.load(F.OUT / "runs" / f"{init}__sp{sp}.npz")) if budget == "all" else \
            (lambda init, sp, b=budget: np.load(OUT / "runs" / f"{b}__{init}__sp{sp}.npz"))
        R = {(init, sp): load(init, sp) for init in F.INITS for sp in S1.SPLITS}
        row = dict(labels_per_class=budget,
                   lr=chosen_lr(budget) if budget != "all" else float(R["imagenet", 0]["lr"]))
        for test, key, yy, Bx in [("HAM10000", "te_pred", lambda sp: yte[sp], Bh),
                                  ("ISIC", "isic_pred", lambda sp: ye, Be)]:
            acc = {init: np.mean([ba(R[init, sp][key], yy(sp)) for sp in S1.SPLITS]) for init in F.INITS}
            row[f"{test} ImageNet start"] = acc["imagenet"]
            row[f"{test} plant start"] = np.mean([acc[f"{F.SOURCE}_s{t}"] for t in F.SOURCE_SEEDS])
            gg, lo, hi, cells = Bx.gain(lambda t, sp: (R[f"{F.SOURCE}_s{t}", sp][key] == yy(sp)).astype(float)
                                        - (R["imagenet", sp][key] == yy(sp)).astype(float))
            row[f"{test} plant - ImageNet"] = f"{100 * gg:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] " \
                                              f"{sum(x > 0 for x in cells)}/{len(cells)}"
            if test == "ISIC":
                row["plant start helps (ISIC CI > 0)"] = bool(lo > 0)
        rows.append(row)
    D = pd.DataFrame(rows).set_index("labels_per_class")
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT.parent / "ft_curve.csv")
    txt = "\n".join(["Fine-tuning from an ImageNet start vs a healthy-vs-diseased PlantVillage start (seeds 0-2), whole "
                     "network; balanced accuracy, mean over the 5 splits; gain = paired 95% CI and seed x split cells "
                     "positive (experiments/fine_tuning/finetune_curve.py; tests in a written plan).", "",
                     D.round(2).T.to_string()])
    (OUT.parent / "ft_curve.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["recipe", "run", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    {"recipe": lambda: recipe(a.task), "run": lambda: run(a.task), "summarize": summarize}[a.step]()
