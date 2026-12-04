"""Pilot test of whether PlantVillage or Food-101 training still matters once the whole network is fine-tuned.

The network starts as a linear probe on the HAM10000 shots and is then fine-tuned end to end. This runs for every
condition (ImageNet, and Plant and Food x 3 training seeds), lesion-grouped split (the same 5 as the corrected pilot,
second_pilot.py), shot draw (5) and k (10, 50):
  1. The head sits on the condition's readout chosen on validation, by the frozen analysis's rule (best mean
     validation balanced accuracy over 20 draws). It starts as the frozen logistic regression fitted on the k shots,
     so at step 0 the network reproduces the frozen classifier.
  2. The whole network and the head are fine-tuned on the shots, with one recipe per k. The learning rate is chosen on
     validation only, averaged over ImageNet, Plant and Food and 3 draws. ResNet BatchNorm statistics stay frozen.
  3. The split's test set is predicted once.
k = 50 reuses the first 5 frozen-analysis draws, so frozen and fine-tuned results are paired on the same images. k = 10
gets 20 new draws from the same inner training set, and the first 5 are fine-tuned.

The frozen features and predictions were first computed on a Mac, and the fine-tuning ran on the cluster's GPUs. The
check step confirms that step 0 on the cluster still gives the frozen predictions.

Usage, from the project root (PILOT_ARCH as in second_pilot.py):
  python experiments/fine_tuning/pilot_finetune.py STEP
where STEP is one of
  cache       EVAL_TF images as uint8, for fast test-set evaluation
  frozen      frozen logistic regression at k = 10 (readout choice and baseline)
  check       the step-0 network and head reproduce the frozen predictions
  bootcheck   the bootstrap here reproduces a confidence interval of the corrected pilot
  recipe      learning rate on validation (split 0, draws 0-2)
  run         all fine-tuning runs; resumable, one file per run
  summarize   tables and paired gains -> OUT_FT/summary.txt
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P   # noqa: E402
import second_pilot as Q  # noqa: E402
from common import bootstrap as _BS, data as _D, heads as _H  # noqa: E402

OUT_FT = P.ROOT / "outputs" / ("pilot_finetune" if Q.ARCH == "resnet50" else "pilot_finetune_vit")
RUNS = OUT_FT / "runs"
CACHE = P.ROOT / "outputs" / "pilot_finetune" / "eval_u8.npy"   # same preprocessing for both architectures
FT_CONDS = ["imagenet"] + [f"{s}_s{t}" for s in Q.SOURCES for t in Q.SEEDS]
FT_FAMILIES = ["imagenet"] + Q.SOURCES
KS_FT = [10, 50]
DRAWS = 5                 # fine-tuned draws per (split, k)
FROZEN_DRAWS = 20
STEPS = 100
BATCH = 32
MOMENTUM = 0.9
WD = 1e-4
# Gradient clipping for both architectures. Without it, frozen-BatchNorm ResNet fine-tuning diverged at lr >= 1e-3
# (pilot_finetune/recipe_noclip.json). The ViT source training already used the same clip.
CLIP = 1.0
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]     # 1e-2 extends the first grid, whose best value was its largest (3e-3)
# ResNet BatchNorm statistics stay frozen during fine-tuning. Under gradient clipping, train-mode BN starts with
# 13-35x larger gradients, since its batch-statistics features no longer match the logistic-regression head. It
# then trains with a much smaller effective step, so it is not compared. The ViT has no BatchNorm.
BN_MODES = ["frozen"] if Q.ARCH == "resnet50" else ["train"]
RECIPE_DRAWS = [0, 1, 2]
RECIPE_CONDS = ["imagenet", "plant_s0", "food_s0"]
NC = len(P.HAM_CLASSES)
MEAN = torch.tensor(P.MEAN).view(1, 3, 1, 1)
STD = torch.tensor(P.STD).view(1, 3, 1, 1)


# ---------------------------------------------------------------- device
def gpu_setup():
    dev = P.device()
    if dev.type == "cuda":                       # full fp32, as on the Mac (no TF32 on Ampere and later GPUs)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return dev


def gpu_name(dev):
    return torch.cuda.get_device_name(0) if dev.type == "cuda" else dev.type


def free_memory(dev):
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- data
def setup():
    df = P.ham_table()
    y = df["y"].values
    splits = Q.make_splits(df)
    shots = {}
    for sp in Q.SPLITS:
        itr = splits[sp]["itr"]
        rng = np.random.RandomState(2000 + sp)
        k10 = [np.concatenate([rng.choice(itr[y[itr] == c], 10, replace=False) for c in range(NC)])
               for _ in range(FROZEN_DRAWS)]
        shots[sp] = {10: k10, 50: splits[sp]["shots"][50]}
    return df, y, splits, shots


def load_shot_images(df, idx, dev):
    return [torch.from_numpy(np.asarray(Image.open(df["path"].values[i]).convert("RGB")).copy())
            .permute(2, 0, 1).contiguous().to(dev) for i in idx]


def augment(imgs, bi, dev):
    """Same augmentation as P.TRAIN_TF (random resized crop, scale 0.5-1, then horizontal flip), on the GPU."""
    from torchvision.transforms import RandomResizedCrop
    out = []
    for i in bi.tolist():
        img = imgs[i]
        top, left, h, w = RandomResizedCrop.get_params(img, scale=[0.5, 1.0], ratio=[3 / 4, 4 / 3])
        crop = img[:, top:top + h, left:left + w].unsqueeze(0).float()
        crop = nn.functional.interpolate(crop, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        if torch.rand(1).item() < 0.5:
            crop = crop.flip(-1)
        out.append(crop)
    x = torch.cat(out).div_(255)
    return (x - MEAN.to(dev)) / STD.to(dev)


# ---------------------------------------------------------------- frozen classifier at k=10
def frozen():
    from joblib import Parallel, delayed
    df, y, splits, shots = setup()

    def job(c, r, sp, split, draws):
        import warnings
        warnings.filterwarnings("ignore")
        F = np.load(Q.OUT2 / f"feats_{c}.npz")
        X, dims = Q.readout(F, r)
        val_ba, test_pred = [], []
        for idx in draws:
            pv, pt = Q.fit_predict(X, y, idx, [split["val"], split["te"]], dims)
            val_ba.append(Q.balanced_acc(pv, y[split["val"]]))
            test_pred.append(pt.astype(np.int8))
        return c, r, sp, np.array(val_ba), np.stack(test_pred)

    jobs = [(c, r, sp) for c in FT_CONDS for r in Q.READOUTS for sp in Q.SPLITS]
    out = Parallel(n_jobs=8, verbose=2)(delayed(job)(c, r, sp, splits[sp], shots[sp][10]) for c, r, sp in jobs)
    store = {}
    for c, r, sp, v, t in out:
        store[f"{c}|{r}|{sp}|10|val_ba"] = v
        store[f"{c}|{r}|{sp}|10|test_pred"] = t
    OUT_FT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_FT / "frozen_k10.npz", **store)
    print("saved", len(store), "arrays")


def frozen_store(k):
    return np.load(OUT_FT / "frozen_k10.npz") if k == 10 else np.load(Q.OUT2 / "preds.npz")


# ---------------------------------------------------------------- model
class Head(nn.Module):
    """The frozen analysis's logistic regression as a layer. It standardises with the shots' statistics (each stage of
    the concatenated readout weighted equally), then applies a linear map. mu and inv stay fixed, and fc is trained."""
    def __init__(self, mu, inv, W, b):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("inv", torch.tensor(inv, dtype=torch.float32))
        self.fc = nn.Linear(W.shape[1], W.shape[0])
        with torch.no_grad():
            self.fc.weight.copy_(torch.tensor(W, dtype=torch.float32))
            self.fc.bias.copy_(torch.tensor(b, dtype=torch.float32))

    def forward(self, f):
        return self.fc((f - self.mu) * self.inv)


def readout_keys(r):
    return Q.STAGES if r == "cat" else [r]


class Net(nn.Module):
    def __init__(self, backbone, keys, head):
        super().__init__()
        self.backbone, self.keys, self.head = backbone, keys, head

    def forward(self, x):
        f = Q.stage_features(self.backbone, x)
        return self.head(torch.cat([f[k] for k in self.keys], 1))


_FEATS = {}


def feats(cond):
    if cond not in _FEATS:
        _FEATS[cond] = dict(np.load(Q.OUT2 / f"feats_{cond}.npz"))
    return _FEATS[cond]


def make_net(cond, r, y, idx, dev):
    X, dims = Q.readout(feats(cond), r)
    return Net(Q.build(cond), readout_keys(r), fit_head(X, y, idx, dims)).to(dev)


@torch.no_grad()
def predict(net, images, idx, dev, bs=128):
    net.eval()
    out = []
    for s in range(0, len(idx), bs):
        x = torch.from_numpy(images[idx[s:s + bs]]).to(dev).float().div_(255)
        out.append(net((x - MEAN.to(dev)) / STD.to(dev)).argmax(1).cpu())
    return torch.cat(out).numpy().astype(np.int8)


def run_seed(sp, k, d):
    """Identical for every condition, so all conditions see the same batches and augmentations."""
    return 100000 * sp + 1000 * k + d


def finetune(net, imgs, ys, lr, bn_mode, seed, dev):
    params = list(net.parameters())
    opt = torch.optim.SGD(params, lr=lr, momentum=MOMENTUM, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    lossf = nn.CrossEntropyLoss()
    torch.manual_seed(seed)                       # after model construction, which consumes the RNG
    g = torch.Generator().manual_seed(seed)
    ys = torch.as_tensor(ys, dtype=torch.long)
    log, tot, correct, n, gsum = [], 0.0, 0, 0, 0.0
    for step in range(STEPS):
        net.train()
        if bn_mode == "frozen":                   # keep each network's own BN statistics
            for mod in net.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        bi = torch.randint(0, len(imgs), (BATCH,), generator=g)
        x, yb = augment(imgs, bi, dev), ys[bi].to(dev)
        logits = net(x)
        loss = lossf(logits, yb)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        opt.zero_grad(); loss.backward()
        gsum += float(torch.nn.utils.clip_grad_norm_(params, CLIP if CLIP else float("inf")))
        opt.step(); sched.step()
        tot += loss.item() * BATCH; correct += (logits.argmax(1) == yb).sum().item(); n += BATCH
        if (step + 1) % 10 == 0:
            log.append(dict(step=step + 1, loss=tot / n, train_acc=correct / n, grad_norm=gsum / 10))
            tot, correct, n, gsum = 0.0, 0, 0, 0.0
    if n:                                         # last partial window, when STEPS is not a multiple of 10
        log.append(dict(step=STEPS, loss=tot / n, train_acc=correct / n, grad_norm=gsum / (n // BATCH)))
    return log


def run_name(cond, sp, k, d):
    return f"{cond}__sp{sp}__k{k}__d{d}.npz"


# ---------------------------------------------------------------- checks
def check():
    """Step 0 (no fine-tuning) must reproduce the frozen logistic regression's test predictions."""
    df, y, splits, shots = setup()
    images = np.load(CACHE, mmap_mode="r")
    dev = gpu_setup()
    sp, d = 0, 0
    te = splits[sp]["te"]
    worst = 1.0
    for k in KS_FT:
        S = frozen_store(k)
        for c in RECIPE_CONDS:
            r = chosen_readout(S, c, sp, k)
            idx = shots[sp][k][d]
            net = make_net(c, r, y, idx, dev)
            # Head on cached features (tests the folding of the scaler into the head) ...
            X, _ = Q.readout(feats(c), r)
            with torch.no_grad():
                p_head = net.head.cpu()(torch.from_numpy(X[te])).argmax(1).numpy()
            net.head.to(dev)
            # ... and the full network on cached images (tests feature extraction as well).
            p_net = predict(net, images, te, dev)
            ref = S[f"{c}|{r}|{sp}|{k}|test_pred"][d]
            print(f"k={k} {c:9s} readout={r:4s} head-on-cached-features agree {100 * (p_head == ref).mean():.2f}%  "
                  f"network agree {100 * (p_net == ref).mean():.2f}%  BA ref {100 * Q.balanced_acc(ref, y[te]):.2f} "
                  f"network {100 * Q.balanced_acc(p_net, y[te]):.2f}", flush=True)
            worst = min(worst, (p_net == ref).mean())
    print(f"device: {gpu_name(dev)}; lowest step-0 agreement with the frozen classifier: {100 * worst:.2f}%")
    if worst < 0.99:
        sys.exit("step 0 no longer reproduces the frozen classifier (< 99% agreement); stopping")


def split_info(df, splits):
    y_all, les = df["y"].values, df["lesion_id"].values
    te = {sp: splits[sp]["te"] for sp in Q.SPLITS}
    yte = {sp: y_all[te[sp]] for sp in Q.SPLITS}
    lesion_idx = {sp: pd.factorize(les[te[sp]])[0] for sp in Q.SPLITS}
    return te, yte, lesion_idx


def cond_for(fam, t):
    return "imagenet" if fam == "imagenet" else f"{fam}_s{t}"


def bootcheck():
    """Reproduce the corrected pilot's frozen plant - imagenet gains (best readout) with this module's bootstrap."""
    df, y, splits, shots = setup()
    te, yte, lesion_idx = split_info(df, splits)
    S = np.load(Q.OUT2 / "preds.npz")
    B = Boot(te, yte, lesion_idx)

    def cbar(fam, t, sp, k):
        c = cond_for(fam, t)
        return (S[f"{c}|{chosen_readout(S, c, sp, k)}|{sp}|{k}|test_pred"] == yte[sp][None]).mean(0)

    for k in Q.KS:
        g, lo, hi, _ = B.gain(lambda t, sp: cbar("plant", t, sp, k) - cbar("imagenet", t, sp, k))
        print(f"frozen plant - imagenet, best, k={k}: {100 * g:+.3f} [{100 * lo:+.3f}, {100 * hi:+.3f}]")


# ---------------------------------------------------------------- recipe and runs
def recipe():
    """Choose the learning rate on split 0's validation set only, by the best mean validation balanced accuracy over
    RECIPE_CONDS x RECIPE_DRAWS. Resumable, since rows already in recipe.json are reused."""
    df, y, splits, shots = setup()
    dev = gpu_setup()
    sp = 0
    val = splits[sp]["val"]
    images = np.load(CACHE, mmap_mode="r")
    path = OUT_FT / "recipe.json"
    rows = json.load(open(path))["rows"] if path.exists() else []
    for row in rows:
        row.setdefault("draw", 0)          # the first clipped search used draw 0 only
    done = {(row["k"], row["lr"], row["bn"], row["cond"], row["draw"]) for row in rows}
    for k in KS_FT:
        S = frozen_store(k)
        for d in RECIPE_DRAWS:
            idx = shots[sp][k][d]
            imgs = None
            for lr in LRS:
                for bn in BN_MODES:
                    for c in RECIPE_CONDS:
                        if (k, lr, bn, c, d) in done:
                            continue
                        if imgs is None:
                            imgs = load_shot_images(df, idx, dev)
                        r = chosen_readout(S, c, sp, k)
                        t0 = time.time()
                        net = make_net(c, r, y, idx, dev)
                        try:
                            log = finetune(net, imgs, y[idx], lr, bn, run_seed(sp, k, d), dev)
                            val_ba = 100 * Q.balanced_acc(predict(net, images, val, dev), y[val])
                        except FloatingPointError as e:     # a diverged run scores chance, so it is never chosen
                            print(f"DIVERGED k{k} d{d} lr{lr} {bn} {c}: {e}", flush=True)
                            nan = float("nan")
                            log, val_ba = [dict(loss=nan, train_acc=nan, grad_norm=nan)], 100 / NC
                        rows.append(dict(k=k, draw=d, lr=lr, bn=bn, cond=c, readout=r, val_ba=val_ba,
                                         frozen_val_ba=100 * S[f"{c}|{r}|{sp}|{k}|val_ba"][d],
                                         final_loss=log[-1]["loss"], final_train_acc=log[-1]["train_acc"],
                                         first_grad_norm=log[0]["grad_norm"], last_grad_norm=log[-1]["grad_norm"],
                                         sec=round(time.time() - t0)))
                        done.add((k, lr, bn, c, d))
                        print(rows[-1], flush=True)
                        json.dump(dict(rows=rows), open(path, "w"), indent=1)
                        del net
                        free_memory(dev)
    t = recipe_rows(rows)
    assert len(t) == len(KS_FT) * len(RECIPE_DRAWS) * len(LRS) * len(BN_MODES) * len(RECIPE_CONDS), len(t)
    mean = t.groupby(["k", "lr", "bn"]).val_ba.mean()
    chosen = {}
    for k in KS_FT:
        lr, bn = mean.loc[k].idxmax()
        chosen[str(k)] = dict(lr=float(lr), bn=bn)
    json.dump(dict(rows=rows, chosen=chosen), open(path, "w"), indent=1)
    print(mean.round(2).to_string())
    print("chosen:", chosen)
    for k, v in chosen.items():
        if v["lr"] == max(LRS):
            print(f"WARNING: k={k}: the best learning rate is the largest in the grid ({v['lr']:g})")


def recipe_rows(rows):
    """The rows the recipe is chosen from (the file also keeps excluded train-mode BatchNorm rows)."""
    t = pd.DataFrame(rows)
    if "draw" not in t:
        t["draw"] = 0
    t["draw"] = t["draw"].fillna(0).astype(int)
    return t[t.bn.isin(BN_MODES) & t.draw.isin(RECIPE_DRAWS) & t.lr.isin(LRS)]


def diverged_name(cond, sp, k, d):
    return "diverged_" + run_name(cond, sp, k, d) + ".txt"


def run(draws=None):
    """draws: subset of range(DRAWS) to fine-tune (e.g. one per SLURM array task); default all."""
    df, y, splits, shots = setup()
    dev = gpu_setup()
    chosen = json.load(open(OUT_FT / "recipe.json"))["chosen"]
    images = np.load(CACHE, mmap_mode="r")
    RUNS.mkdir(parents=True, exist_ok=True)
    finished = lambda c, sp, k, d: ((RUNS / run_name(c, sp, k, d)).exists()
                                    or (RUNS / diverged_name(c, sp, k, d)).exists())
    draws = list(range(DRAWS)) if draws is None else sorted(draws)
    assert set(draws) <= set(range(DRAWS)), draws
    total = len(draws) * len(Q.SPLITS) * len(KS_FT) * len(FT_CONDS)
    done = sum(finished(c, sp, k, d) for d in draws for sp in Q.SPLITS for k in KS_FT for c in FT_CONDS)
    print(f"draws {draws} on {gpu_name(dev)}: {done}/{total} runs already done; recipe {chosen}", flush=True)
    t_start, n_new = time.time(), 0
    # Draw-major order, so after each draw every (condition, split, k) cell has one more fine-tuned run.
    for d in draws:
        for sp in Q.SPLITS:
            te = splits[sp]["te"]
            for k in KS_FT:
                todo = [c for c in FT_CONDS if not finished(c, sp, k, d)]
                if not todo:
                    continue
                S = frozen_store(k)
                idx = shots[sp][k][d]
                imgs = load_shot_images(df, idx, dev)
                lr, bn = chosen[str(k)]["lr"], chosen[str(k)]["bn"]
                for c in todo:
                    r = chosen_readout(S, c, sp, k)
                    t0 = time.time()
                    net = make_net(c, r, y, idx, dev)
                    try:
                        log = finetune(net, imgs, y[idx], lr, bn, run_seed(sp, k, d), dev)
                    except FloatingPointError as e:   # keep going; summarize() drops this draw for every condition
                        (RUNS / diverged_name(c, sp, k, d)).write_text(str(e))
                        print(f"DIVERGED d{d} sp{sp} k{k} {c}: {e}", flush=True)
                        done += 1
                        del net
                        continue
                    pred = predict(net, images, te, dev)
                    tmp = RUNS / ("tmp_" + run_name(c, sp, k, d))
                    np.savez(tmp, pred=pred, readout=r, lr=lr, bn=bn, log=json.dumps(log), sec=time.time() - t0,
                             device=gpu_name(dev))
                    os.replace(tmp, RUNS / run_name(c, sp, k, d))
                    done += 1; n_new += 1
                    eta = (time.time() - t_start) / n_new * (total - done) / 3600
                    print(f"[{done}/{total}] d{d} sp{sp} k{k} {c} ({r}): test BA {100 * Q.balanced_acc(pred, y[te]):.1f} "
                          f"loss {log[-1]['loss']:.3f} {time.time() - t0:.0f}s  ETA {eta:.1f} h", flush=True)
                    del net
                    free_memory(dev)


def summarize():
    df, y, splits, shots = setup()
    te, yte, lesion_idx = split_info(df, splits)
    rec = json.load(open(OUT_FT / "recipe.json"))
    have = lambda c, sp, k, d: (RUNS / run_name(c, sp, k, d)).exists()
    draws = {k: [d for d in range(DRAWS) if all(have(c, sp, k, d) for c in FT_CONDS for sp in Q.SPLITS)]
             for k in KS_FT}
    ks = [k for k in KS_FT if draws[k]]
    n_div = len(list(RUNS.glob("diverged_*")))
    Sf = {k: frozen_store(k) for k in KS_FT}
    B = Boot(te, yte, lesion_idx)
    nt, ns = len(Q.SEEDS), len(Q.SPLITS)

    CB, heads, logs = {}, {}, {}
    for fam in FT_FAMILIES:
        for t in Q.SEEDS:
            for sp in Q.SPLITS:
                for k in ks:
                    c = cond_for(fam, t)
                    r = chosen_readout(Sf[k], c, sp, k)
                    fz = Sf[k][f"{c}|{r}|{sp}|{k}|test_pred"][draws[k]]
                    runs = [np.load(RUNS / run_name(c, sp, k, d)) for d in draws[k]]
                    assert all(str(z["readout"]) == r for z in runs)
                    ft = np.stack([z["pred"] for z in runs])
                    CB[fam, t, sp, k, "frozen"] = (fz == yte[sp][None]).mean(0)
                    CB[fam, t, sp, k, "ft"] = (ft == yte[sp][None]).mean(0)
                    if fam != "imagenet" or t == Q.SEEDS[0]:
                        heads.setdefault((fam, k), []).append(r)
                        for z in runs:
                            lg = json.loads(str(z["log"]))
                            logs.setdefault((fam, k), []).append((lg[0], lg[-1]))

    arch_name = "ResNet-50" if Q.ARCH == "resnet50" else "ViT-S/16 (DeiT-S)"
    bn_text = ("BatchNorm running statistics frozen during fine-tuning (each network keeps its own statistics, "
               "the carrier of the frozen-feature plant effect; BN affine parameters train)"
               if Q.ARCH == "resnet50" else "no BatchNorm")
    lines = [f"Leaves to Lesions -- full fine-tuning check ({arch_name}, supervised ImageNet-1k).",
             f"{nt} training seeds x {ns} lesion-grouped splits (as pilot2) x "
             + ", ".join(f"{len(draws[k])} draws at k={k}" for k in KS_FT) + ". "
             f"Balanced accuracy (%) on each split's test set; chance = {100 / NC:.1f}%.",
             "Head: each condition's validation-chosen readout (frozen-analysis rule), initialised from the frozen "
             "logistic regression on the shots; then the whole network + head are fine-tuned "
             f"({STEPS} SGD steps, batch {BATCH}, momentum {MOMENTUM}, weight decay {WD}, cosine schedule, "
             f"gradient-norm clip {CLIP}; {bn_text}).",
             "The clip is active at essentially every step (pre-clip norms in the first table), so the learning rate "
             "acts as a step length.",
             "Learning rate per k chosen on split 0's validation set only (mean over ImageNet / Plant s0 / Food s0 x "
             f"draws {RECIPE_DRAWS[0]}-{RECIPE_DRAWS[-1]}): "
             + "; ".join(f"k={k}: lr {v['lr']:g}" for k, v in rec["chosen"].items()) + ". "
             "A first search without clipping diverged at lr >= 1e-3 (recipe_noclip.json); train-mode BatchNorm "
             "rows in recipe.json are not used (under clipping they train with 13-35x smaller effective steps).",
             "Split 0's validation images make up ~16% of each other split's test set; the per-split column lets "
             "split 0 (disjoint from its own validation set) be checked alone.",
             "'frozen' = the frozen classifier on the same head readout and the same draws (= fine-tuning step 0).",
             "CIs: 95% hierarchical bootstrap over training seeds, splits and test lesions (as pilot2; approximate "
             "with 3 seeds). Exploratory: most HAM10000 lesions were in some earlier test set.\n"]
    if n_div:
        lines.append(f"WARNING: {n_div} fine-tuning runs diverged; their draws are excluded for every condition.\n")

    rows = []
    for fam in FT_FAMILIES:
        for k in ks:
            m = {mode: 100 * np.mean([B.wba(CB[fam, t, sp, k, mode], sp) for t in Q.SEEDS for sp in Q.SPLITS])
                 for mode in ["frozen", "ft"]}
            hs, lg = heads[fam, k], logs[fam, k]
            rows.append(dict(family=fam, k=k, frozen=m["frozen"], fine_tuned=m["ft"], change=m["ft"] - m["frozen"],
                             heads=", ".join(f"{r}:{hs.count(r)}" for r in Q.READOUTS if hs.count(r)),
                             final_train_loss=np.mean([b["loss"] for a, b in lg]),
                             final_train_acc=100 * np.mean([b["train_acc"] for a, b in lg]),
                             grad_norm_first10=np.mean([a["grad_norm"] for a, b in lg]),
                             grad_norm_last10=np.mean([b["grad_norm"] for a, b in lg])))
    lines.append("Mean balanced accuracy (%), training diagnostics and pre-clip gradient norms:\n")
    lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    comps = [("plant", "ft", "imagenet", "ft"), ("food", "ft", "imagenet", "ft"), ("plant", "ft", "food", "ft"),
             ("imagenet", "ft", "imagenet", "frozen"), ("plant", "ft", "plant", "frozen"),
             ("food", "ft", "food", "frozen"), ("plant", "ft", "imagenet", "frozen"),
             ("plant", "frozen", "imagenet", "frozen")]
    rows = []
    for a, ma, b, mb in comps:
        for k in ks:
            g, lo, hi, cells = B.gain(lambda t, sp: CB[a, t, sp, k, ma] - CB[b, t, sp, k, mb])
            rows.append(dict(comparison=f"{a} {ma} - {b} {mb}", k=k, gain=100 * g,
                             ci=f"[{100 * lo:+.1f}, {100 * hi:+.1f}]",
                             per_seed=" / ".join(f"{100 * np.mean(cells[i * ns:(i + 1) * ns]):+.1f}" for i in range(nt)),
                             per_split=" / ".join(f"{100 * np.mean([cells[i * ns + j] for i in range(nt)]):+.1f}"
                                                  for j in range(ns)),
                             cells_positive=f"{sum(c > 0 for c in cells)}/{len(cells)} (ties {sum(c == 0 for c in cells)})"))
    lines.append("\nPaired gains (points of balanced accuracy; per_split lists splits 0-4):\n")
    lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.1f}"))

    lines.append("\nTraining-seed spread, fine-tuned (split-averaged score per seed):\n")
    rows = []
    for fam in Q.SOURCES:
        for k in ks:
            per_seed = [100 * np.mean([B.wba(CB[fam, t, sp, k, "ft"], sp) for sp in Q.SPLITS]) for t in Q.SEEDS]
            rows.append(dict(family=fam, k=k, seeds=" / ".join(f"{v:.1f}" for v in per_seed), sd=np.std(per_seed, ddof=1)))
    lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    lines.append("\nPer-class recall change, plant ft - imagenet ft (points; mean over seeds x splits):\n")
    rows = []
    for k in ks:
        dlt = np.zeros(NC)
        for t in Q.SEEDS:
            for sp in Q.SPLITS:
                for c in range(NC):
                    msk = yte[sp] == c
                    dlt[c] += CB["plant", t, sp, k, "ft"][msk].mean() - CB["imagenet", t, sp, k, "ft"][msk].mean()
        dlt = 100 * dlt / (nt * ns)
        rows.append(dict(k=k, **{c: dlt[i] for i, c in enumerate(P.HAM_CLASSES)},
                         **{"MEL+BKL+BCC contribution (pts)": dlt[[0, 4, 2]].sum() / NC, "BA gain (pts)": dlt.sum() / NC}))
    lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.1f}"))

    lines.append("\nLearning-rate search (split 0 validation balanced accuracy %, mean over the recipe draws):\n")
    rt = recipe_rows(rec["rows"])
    piv = rt.pivot_table(index=["k", "lr"], columns="cond", values="val_ba", aggfunc="mean")[RECIPE_CONDS]
    piv["mean"] = piv.mean(1)
    extra = rt.groupby(["k", "lr"]).agg(frozen_val_ba=("frozen_val_ba", "mean"), train_acc=("final_train_acc", "mean"),
                                        grad_first10=("first_grad_norm", "mean"), grad_last10=("last_grad_norm", "mean"))
    lines.append(piv.join(extra).reset_index().to_string(index=False, formatters={"lr": "{:g}".format},
                                                         float_format=lambda v: f"{v:.2f}"))

    mac = OUT_FT / "recipe_mac.json"
    if mac.exists():
        # recipe_mac.json holds the same recipe runs, made first on the Mac (Apple GPU). Comparing them with the
        # cluster's runs shows how much the hardware alone moves a fine-tuning result.
        keys = ["k", "draw", "lr", "bn", "cond"]
        m = recipe_rows(json.load(open(mac))["rows"])[keys + ["val_ba"]]
        both = rt[keys + ["val_ba"]].merge(m, on=keys, suffixes=("_here", "_mac"))
        if len(both):
            dlt = both.val_ba_here - both.val_ba_mac
            lines.append(f"\nSame recipe runs on the Mac vs here ({len(both)} configurations): validation balanced accuracy "
                         f"differs by {dlt.abs().mean():.2f} points on average (max {dlt.abs().max():.2f}; mean signed "
                         f"{dlt.mean():+.2f}).")

    devices = set()
    for p in RUNS.glob("*.npz"):
        if not p.name.startswith("tmp_"):
            z = np.load(p)
            if "device" in z.files:
                devices.add(str(z["device"]))
    if devices:
        lines.append(f"\nFine-tuning hardware: {', '.join(sorted(devices))}.")

    txt = "\n".join(lines)
    (OUT_FT / "summary.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# The settings are read at call time, since other scripts reassign some of them.
def cache():
    df = P.ham_table()
    OUT_FT.mkdir(parents=True, exist_ok=True)
    i = _D.cache_images(list(zip(df["path"], df["y"])), CACHE, 256, workers=6)
    print("cached", i, "images")


def chosen_readout(S, cond, sp, k):
    return _H.best_readout(S, Q.READOUTS, sp, k, prefix=f"{cond}|")


def fit_head(X, y, idx, dims):
    """Same fit as Q.fit_predict, returned as a Head."""
    mu, sd, scale = _H.shot_scaling(X[idx], dims)
    clf = _H.lr_fit((X[idx] - mu) / sd * scale, y[idx])
    return Head(mu, scale / sd, clf.coef_, clf.intercept_)


class Boot(_BS.Boot):
    """The corrected pilot's hierarchical bootstrap over training seeds, splits and test lesions. Classes are averaged
    with a plain mean, and the RandomState(0) draw order is the same, so the corrected pilot's intervals reproduce."""
    def __init__(self, te, yte, lesion_idx):
        super().__init__(yte, lesion_idx, NC, Q.SEEDS, Q.SPLITS, Q.N_BOOT, nan="propagate")

    def wba(self, cbar, sp):
        return self.ba(cbar, sp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cache", "frozen", "check", "bootcheck", "recipe", "run", "summarize"])
    ap.add_argument("--draw", type=int, action="append", help="run: only this draw (repeatable)")
    a = ap.parse_args()
    if a.step == "run":
        run(a.draw)
    else:
        dict(cache=cache, frozen=frozen, check=check, bootcheck=bootcheck, recipe=recipe,
             summarize=summarize)[a.step]()
