"""Is self-supervision on unlabeled skin a better use of effort than plants, and does keeping ImageNet's features help?

The tests and decision rules were fixed before any run. DINO ViT-S with 6 seeds,
and the plant recipe (blocks 7-12 + norm, 840 steps of 64, SGD 0.01 with a cosine schedule, clipping 1). The new
networks are:
  skin                 DINO's self-supervised loss on the 10,015 HAM10000 images without labels, continued from the
                       released DINO checkpoint (backbone + DINO head). The teacher is kept, as in DINO.
  skin_plant           the same, plus PlantVillage healthy vs diseased (plant_disease2's images per seed), with the
                       two losses added
  plant_disease2_lite  plant_disease2's images and steps at a tenth of the learning rate (e1_screen.py)
Three pairs of networks are also scored with their features side by side (no training): ImageNet + plants alone,
ImageNet + lighter plants, and ImageNet + Food-101 (the control).

Steps (SLURM jobs in longleaf/8_unlabeled_images/unlabeled_skin/):
  overlap         ISIC 2018 test images most similar to a HAM10000 image, with a contact sheet (CPU)
  fetch           the released DINO ViT-S checkpoint with its DINO head (login node)
  smoke           a few steps of each new network, nothing saved (GPU)
  train --task i  one network, one seed (GPU; i in 0-17)
  features        the new networks on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA (GPU)
  evaluate        few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin            correctness on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  combos          the side-by-side combinations on every test (CPU)
  summarize       -> pilot/out_s26/summary.txt (CPU)
"""
import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_pilot2 as Q       # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402
import e7_combining_features as S24    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s26"
SEEDS = S22.SEEDS
B = "vits_dino"
DINO_FULL = S1.DATA / "dino" / "dino_deitsmall16_pretrain_full_checkpoint.pth"
DINO_URL = ("https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/"
            "dino_deitsmall16_pretrain_full_checkpoint.pth")
SSL = ["skin", "skin_plant"]
NEW = SSL + S1.STAGE26_SOURCES
RUNS = list(itertools.product(NEW, SEEDS))
STEPS = 840                                   # the plant networks' 10 epochs of 84 batches
LOCAL_CROPS = 8
T_TEACHER, T_STUDENT, CENTER_M, EMA_START = 0.07, 0.1, 0.9, 0.996
NETS = {B: ["imagenet", "plant_disease2", "food", "skin", "skin_plant", "plant_disease2_lite"]}
COMBOS = {"inet_plant": lambda t: [(B, "imagenet"), (B, f"plant_disease2_s{t}")],
          "inet_lite": lambda t: [(B, "imagenet"), (B, f"plant_disease2_lite_s{t}")],
          "inet_food": lambda t: [(B, "imagenet"), (B, f"food_s{t}")]}
NAMES = {(B, "imagenet"): "ImageNet only", (B, "plant_disease2"): "Plants alone", (B, "food"): "Food-101",
         (B, "skin"): "Unlabeled skin", (B, "skin_plant"): "Unlabeled skin + plants",
         (B, "plant_disease2_lite"): "Lighter plants",
         ("combo", "inet_plant"): "ImageNet + plants", ("combo", "inet_lite"): "ImageNet + lighter plants",
         ("combo", "inet_food"): "ImageNet + Food-101"}
COMPS = [((B, "skin"), (B, "imagenet")),                     # U1
         ((B, "skin_plant"), (B, "skin")),                   # U2
         ((B, "skin_plant"), (B, "plant_disease2")),         # U3
         (("combo", "inet_lite"), (B, "plant_disease2")),    # K1
         (("combo", "inet_lite"), ("combo", "inet_food")),   # K2
         ((B, "plant_disease2"), (B, "imagenet")),           # the plant gain, for reference
         ((B, "plant_disease2_lite"), (B, "plant_disease2")),
         (("combo", "inet_plant"), (B, "plant_disease2")),
         (("combo", "inet_food"), (B, "imagenet")),
         ((B, "plant_disease2"), (B, "skin")),               # added after the results, not pre-registered
         ((B, "skin_plant"), (B, "imagenet"))]
LABEL = {"pad_ufes20": "PAD-UFES-20", "hiba_derm": "HIBA"}


# ---------------------------------------------------------------- the overlap check
def overlap():
    """Each ISIC 2018 test image's most similar HAM10000 image (cosine of DINO ViT-S ImageNet class tokens), and a
    contact sheet of the 24 most similar pairs."""
    from PIL import ImageDraw
    OUT.mkdir(parents=True, exist_ok=True)
    h = np.load(S1.OUT / B / "ham" / "feats_imagenet.npz")["cls"].astype(np.float32)
    e = np.load(S4.OUT / B / "isic_test" / "feats_imagenet.npz")["cls"].astype(np.float32)
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    sim = e @ h.T
    best, arg = sim.max(1), sim.argmax(1)
    df = pd.DataFrame(dict(isic=np.arange(len(e)), ham=arg, cosine=best)).sort_values("cosine", ascending=False)
    df.to_csv(OUT / "overlap.csv", index=False)
    q = np.quantile(best, [0.5, 0.9, 0.99])
    print(f"ISIC test images whose most similar HAM10000 image has cosine >= 0.95: {(best >= 0.95).sum()}; "
          f">= 0.90: {(best >= 0.90).sum()}; median {q[0]:.3f}, 90th percentile {q[1]:.3f}, 99th {q[2]:.3f}; "
          f"highest {best.max():.3f}", flush=True)
    _, hi = S1.load_target("ham")
    _, ei = S4.load_isic("isic_test")
    s, cols = 112, 4
    top = df.head(24).reset_index(drop=True)
    sheet = Image.new("RGB", (cols * (2 * s + 12), -(-len(top) // cols) * (s + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in top.iterrows():
        x, y = (i % cols) * (2 * s + 12), (i // cols) * (s + 18)
        for j, img in enumerate([ei[int(r.isic)], hi[int(r.ham)]]):
            sheet.paste(Image.fromarray(np.asarray(img).transpose(1, 2, 0)).resize((s, s)), (x + j * s, y))
        draw.text((x + 2, y + s + 2), f"ISIC {int(r.isic)} / HAM {int(r.ham)}: {r.cosine:.3f}", fill="black")
    sheet.save(OUT / "overlap_top24.png")


# ---------------------------------------------------------------- DINO on unlabeled skin
def fetch():
    import urllib.request
    if DINO_FULL.exists():
        print("exists:", DINO_FULL); return
    tmp = DINO_FULL.with_suffix(".tmp")
    urllib.request.urlretrieve(DINO_URL, tmp)
    tmp.rename(DINO_FULL)
    print(f"downloaded {DINO_FULL} ({DINO_FULL.stat().st_size / 1e6:.0f} MB)")


def load_dino_full():
    """The teacher's backbone and DINO head from the released checkpoint.

    The release holds only the student, the teacher and the last epoch, with no training arguments and no loss
    centre."""
    import torch
    ck = torch.load(DINO_FULL, map_location="cpu", weights_only=True)
    backbone = {k[len("backbone."):]: v for k, v in ck["teacher"].items() if k.startswith("backbone.")}
    head = {k[len("head."):]: v for k, v in ck["teacher"].items() if k.startswith("head.")}
    return backbone, head


def head_config(head_sd):
    """The head's shape, read from its weights.

    The released ViT-S head has no batch norm, and its last layer's norm was trained (weight_g is not all ones)."""
    return dict(in_dim=head_sd["mlp.0.weight"].shape[1], out_dim=head_sd["last_layer.weight_v"].shape[0],
                use_bn="mlp.1.running_mean" in head_sd, norm_last=bool((head_sd["last_layer.weight_g"] == 1).all()))


def dino_head(cfg):
    """DINO's projection head (facebookresearch/dino, Apache 2.0), built as in the released checkpoint."""
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self, in_dim, out_dim, use_bn, norm_last, hidden=2048, bottleneck=256):
            super().__init__()
            bn = (lambda: [nn.BatchNorm1d(hidden)]) if use_bn else (lambda: [])
            self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), *bn(), nn.GELU(), nn.Linear(hidden, hidden), *bn(),
                                     nn.GELU(), nn.Linear(hidden, bottleneck))
            self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck, out_dim, bias=False))
            self.last_layer.weight_g.data.fill_(1)
            if norm_last:
                self.last_layer.weight_g.requires_grad = False

        def forward(self, x):
            return self.last_layer(nn.functional.normalize(self.mlp(x), dim=-1, p=2))

    return Head(**cfg)


def vit(num_classes):
    import timm
    return timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=num_classes, dynamic_img_size=True)


class _Blur:
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 2.0))) if random.random() < self.p else img


class _Solarize:
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        return ImageOps.solarize(img) if random.random() < self.p else img


class MultiCrop:
    """DINO's augmentations: 2 global crops (224 px) and LOCAL_CROPS local crops (96 px)."""
    def __init__(self):
        from torchvision import transforms as T
        bic = T.InterpolationMode.BICUBIC
        jitter = T.Compose([T.RandomHorizontalFlip(), T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                            T.RandomGrayscale(p=0.2)])
        norm = T.Compose([T.ToTensor(), T.Normalize(P.MEAN, P.STD)])
        self.g1 = T.Compose([T.RandomResizedCrop(224, scale=(0.4, 1.0), interpolation=bic), jitter, _Blur(1.0), norm])
        self.g2 = T.Compose([T.RandomResizedCrop(224, scale=(0.4, 1.0), interpolation=bic), jitter, _Blur(0.1),
                             _Solarize(0.2), norm])
        self.lo = T.Compose([T.RandomResizedCrop(96, scale=(0.05, 0.4), interpolation=bic), jitter, _Blur(0.5), norm])

    def __call__(self, img):
        return [self.g1(img), self.g2(img)] + [self.lo(img) for _ in range(LOCAL_CROPS)]


class SkinImages:
    """The 10,015 HAM10000 images (256 px cache), without labels, as DINO multi-crop views."""
    def __init__(self):
        self.path, self.tf, self.images = S1.OUT / "cache" / "ham_u8_256.npy", MultiCrop(), None

    def __len__(self):
        return 10015

    def __getitem__(self, i):
        if self.images is None:                       # opened in each worker
            self.images = np.load(self.path, mmap_mode="r")
        return self.tf(Image.fromarray(np.ascontiguousarray(self.images[i].transpose(1, 2, 0))))


def dino_loss(s_out, t_out, center):
    import torch.nn.functional as F
    s = (s_out / T_STUDENT).chunk(2 + LOCAL_CROPS)
    q = F.softmax((t_out - center) / T_TEACHER, dim=-1).detach().chunk(2)
    terms = [(-qi * F.log_softmax(sv, dim=-1)).sum(-1).mean() for i, qi in enumerate(q) for v, sv in enumerate(s)
             if v != i]
    return sum(terms) / len(terms)


def forever(dl):
    while True:
        yield from dl


def train_ssl(arm, seed, steps=STEPS, save=True, images=None, extra=None):
    """Continue DINO on unlabeled HAM10000 images (skin), with PlantVillage healthy vs diseased added (skin_plant).

    e8_other_organs.py passes images in place of the HAM10000 views, and extra (a two-class dataset of
    (image, label)) in place of the plants."""
    import torch
    import torch.nn as nn
    ck = S1.OUT / B / "ckpt" / f"{arm}_s{seed}.pt"
    if save and ck.exists():
        print("exists:", ck); return
    P.seed_all(seed)
    dev = P.device()
    backbone, head_sd = load_dino_full()
    ref = torch.load(S1.DATA / "dino" / "dino_deitsmall16_pretrain.pth", map_location="cpu")
    diff = max(float((backbone[k].float() - v.float()).abs().max()) for k, v in ref.items())
    assert diff < 1e-6, f"the full checkpoint's teacher is not the released backbone ({diff})"
    student, teacher = vit(2 if arm == "skin_plant" or extra is not None else 0), vit(0)
    for m in (student, teacher):
        missing, unexpected = m.load_state_dict(backbone, strict=False)
        assert not unexpected and set(missing) <= S1.head_keys(B), (missing, unexpected)
    cfg = head_config(head_sd)
    s_head, t_head = dino_head(cfg), dino_head(cfg)
    s_head.load_state_dict(head_sd)
    t_head.load_state_dict(head_sd)
    trainable = tuple(f"blocks.{i}." for i in Q.VIT_TRAINED) + ("norm.", "head.")
    for n, p in student.named_parameters():
        p.requires_grad = n.startswith(trainable)
    for p in itertools.chain(teacher.parameters(), t_head.parameters()):
        p.requires_grad = False
    for m in (student, teacher, s_head, t_head):
        m.to(dev)
    workers = S1.cpus()
    skin = forever(torch.utils.data.DataLoader(SkinImages() if images is None else images, batch_size=S1.BATCH,
                                               shuffle=True, drop_last=True,
                                               num_workers=max(1, workers - 2), persistent_workers=True))
    cls = lambda m, x: m.forward_head(m.forward_features(x), pre_logits=True)
    with torch.no_grad():                            # the release has no loss centre, so start at the teacher's mean
        center = torch.cat([t_head(cls(teacher, torch.cat(next(skin)[:2]).to(dev))) for _ in range(10)]).mean(
            0, keepdim=True)
    plants = None
    if arm == "skin_plant":                          # plant_disease2's images for this seed, as in S1.train
        items, _ = S1.source_items("plant_disease2", random.Random(seed))
        extra = P.ImageList(items, P.TRAIN_TF)
    if extra is not None:
        plants = forever(torch.utils.data.DataLoader(extra, batch_size=S1.BATCH, shuffle=True, drop_last=True,
                                                     num_workers=2, persistent_workers=True))
    params = [p for p in itertools.chain(student.parameters(), s_head.parameters()) if p.requires_grad]
    opt = torch.optim.SGD(params, lr=S1.LR, momentum=0.9, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ce = nn.CrossEntropyLoss()
    t_params = dict(itertools.chain(teacher.named_parameters(), (("h." + n, p) for n, p in t_head.named_parameters())))
    s_params = dict(itertools.chain(student.named_parameters(), (("h." + n, p) for n, p in s_head.named_parameters())))
    log, t0, acc = [], time.time(), []
    for step in range(steps):
        student.train(); s_head.train()
        crops = [c.to(dev, non_blocking=True) for c in next(skin)]
        with torch.no_grad():
            t_out = t_head(cls(teacher, torch.cat(crops[:2])))
        s_out = s_head(torch.cat([cls(student, torch.cat(crops[:2])), cls(student, torch.cat(crops[2:]))]))
        loss_ssl = dino_loss(s_out, t_out, center)
        loss = loss_ssl
        if plants is not None:
            x, yb = next(plants)
            logits = student(x.to(dev))
            loss = loss + ce(logits, yb.to(dev))
            acc.append(float((logits.argmax(1).cpu() == yb).float().mean()))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            mom = 1 - (1 - EMA_START) * (math.cos(math.pi * (step + 1) / steps) + 1) / 2
            for n, pt in t_params.items():
                pt.mul_(mom).add_(s_params[n].detach(), alpha=1 - mom)
            center.mul_(CENTER_M).add_(t_out.mean(0, keepdim=True), alpha=1 - CENTER_M)
        if (step + 1) % 84 == 0 or step + 1 == steps:
            with torch.no_grad():
                qt = torch.softmax((t_out - center) / T_TEACHER, dim=-1)
                ent = float((-(qt * qt.clamp_min(1e-12).log()).sum(-1)).mean() / math.log(qt.shape[1]))
                top = float(qt.mean(0).max())
            log.append(dict(step=step + 1, loss_ssl=round(float(loss_ssl), 4), loss=round(float(loss), 4),
                            entropy_ratio=round(ent, 4), top_prototype=round(top, 4),
                            plant_acc=round(float(np.mean(acc[-84:])), 4) if acc else None,
                            sec=round(time.time() - t0)))
            print(log[-1], flush=True)
    collapsed = bool(log[-1]["top_prototype"] > 0.5 or log[-1]["entropy_ratio"] > 0.95)
    print(f"{arm} seed {seed}: collapsed = {collapsed}", flush=True)
    if not save:
        return log
    ck.parent.mkdir(parents=True, exist_ok=True)
    tmp = ck.with_suffix(".tmp")
    torch.save({k: v.cpu() for k, v in teacher.state_dict().items()}, tmp)
    tmp.rename(ck)
    json.dump(dict(backbone=B, source=arm, seed=seed, steps=steps, saved="teacher", log=log, collapsed=collapsed,
                   head=cfg), open(ck.with_suffix(".json"), "w"), indent=1)


def smoke():
    """A few steps of each new network on a GPU, nothing saved, to check memory, speed and finite losses."""
    import torch
    for arm in SSL:
        log = train_ssl(arm, 0, steps=6, save=False)
        print(arm, log[-1], f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        assert all(np.isfinite(r["loss"]) for r in log)
    tmp_out = S1.OUT
    S1.OUT = OUT / "smoke"                           # a short run of the lighter plants, written to a scratch folder
    try:
        steps = S1.fixed_steps
        S1.fixed_steps = lambda source: 6
        S1.train(B, "plant_disease2_lite", 0)
        print("lighter plants:", json.load(open(S1.OUT / B / "ckpt" / "plant_disease2_lite_s0.json"))["lr"], flush=True)
    finally:
        S1.OUT, S1.fixed_steps = tmp_out, steps


# ---------------------------------------------------------------- evaluation
def conds():
    return [f"{a}_s{s}" for a in NEW for s in SEEDS]


def features():
    for t in ["ham", "isic_test"] + S22.SKIN_TESTS:
        S4.extract_conditions(B, t, conds())


def evaluate():
    S4.evaluate_conditions(B, "ham", conds())
    S4.external(B, conds())


def skin():
    S22.NETS, S22.OUT = NETS, OUT                    # the stronger-model comparison's PAD-UFES-20 / HIBA step
    S22.skin()


def _combo_job(n, s, t, r, splits, y, nc, ks):
    S24.COMBOS.update(COMBOS)                        # worker processes import e7_combining_features afresh
    return S24._job(n, s, t, r, splits, y, nc, ks)


def _combo_ext_job(n, s, chosen, splits, y, ks):
    S24.COMBOS.update(COMBOS)
    return S24._ext_job(n, s, chosen, splits, y, ks)


def combos():
    """The evaluate step of the feature-combination test (e7_combining_features.py), for this test's combinations."""
    from joblib import Parallel, delayed
    import e6_other_lesion_targets as G
    OUT.mkdir(parents=True, exist_ok=True)
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    data = {"ham": (y, 7, S1.make_splits(y, g, 7), list(S1.KS))}
    S1.KS = G.KS                                     # make_splits draws shots for the module's k values
    for t in S22.SKIN_TESTS:
        tb = pd.read_csv(S4.OUT / "cache" / f"{t}_index.csv")
        nc = int(tb.y.max()) + 1
        data[t] = (tb.y.values, nc, S1.make_splits(tb.y.values, tb.group.values, nc), list(G.KS))
    rs = S1.readouts(B)
    jobs = [(n, s, t, r) for n in COMBOS for s in SEEDS for t in data for r in rs]
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_combo_job)(n, s, t, r, data[t][2], data[t][0], data[t][1], data[t][3]) for n, s, t, r in jobs)
    res = {}
    for key, rr in out:
        res.setdefault(key, {}).update(rr)
    for t, (yt, nc, splits, ks) in data.items():
        arr = {}
        for n, s in itertools.product(COMBOS, SEEDS):
            S = res[n, s, t]
            for sp, k in itertools.product(S1.SPLITS, ks):
                r = max(rs, key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
                arr[f"{n}|{s}|{sp}|{k}"] = S[f"{r}|{sp}|{k}|test_pred"] == yt[splits[sp]["te"]][None]
        np.savez_compressed(OUT / f"combo_{t}.npz", **arr)
    yh, _, splits_h, ks_h = data["ham"]
    chosen = {(n, s): {(sp, k): max(rs, key=lambda r: res[n, s, "ham"][f"{r}|{sp}|{k}|val_ba"].mean())
                       for sp in S1.SPLITS for k in ks_h} for n in COMBOS for s in SEEDS}
    ext = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_combo_ext_job)(n, s, chosen[n, s], splits_h, yh, ks_h) for n in COMBOS for s in SEEDS)
    ye = S4.load_isic("isic_test")[0]["y"].values
    np.savez_compressed(OUT / "combo_isic_test.npz",
                        **{f"{n}|{s}|{key}": v == ye[None] for (n, s), rr in ext for key, v in rr.items()})


def summarize():
    import e6_other_lesion_targets as G
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    singles = [x for x in NAMES if x[0] != "combo"]
    names = lambda x: [x[1]] if x[1] == "imagenet" else [f"{x[1]}_s{s}" for s in SEEDS]

    def combo(t, ks):
        Z = np.load(OUT / f"combo_{t}.npz")
        return {("combo", f"{n}_s{s}"): {(sp, k): Z[f"{n}|{s}|{sp}|{k}"] for sp in S1.SPLITS for k in ks}
                for n in COMBOS for s in SEEDS}

    isic = {}
    for b, f in singles:
        for c in names((b, f)):
            E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
            isic[b, c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    isic.update(combo("isic_test", S1.KS))
    ham = {(b, c): S22.correct_ham(b, c, yte) for b, f in singles for c in names((b, f))}
    ham.update(combo("ham", S1.KS))
    tests = {"ISIC 2018 test": (isic, S4._boot_ext(len(ye), ye, SEEDS), {sp: ye for sp in S1.SPLITS}, S1.KS),
             "HAM10000 (skin networks saw these images)": (
                 ham, S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7, SEEDS),
                 yte, S1.KS)}
    for t in S22.SKIN_TESTS:
        Z = np.load(OUT / f"correct_{t}.npz")
        yt = {sp: Z[f"y|{sp}"] for sp in S1.SPLITS}
        C = {(b, c): {(sp, k): Z[f"{b}|{c}|{sp}|{k}"] for sp in S1.SPLITS for k in G.KS}
             for b, f in singles for c in names((b, f))}
        C.update(combo(t, G.KS))
        nc = int(max(v.max() for v in yt.values())) + 1
        tests[LABEL[t]] = (C, S4.BootS(yt, {sp: Z[f"g|{sp}"] for sp in S1.SPLITS}, nc, SEEDS), yt, G.KS)
    dropped = OUT / "overlap_drop.txt"               # ISIC test images with a HAM10000 image at cosine >= 0.95
    drop = [int(v) for v in dropped.read_text().split()] if dropped.exists() else []
    if drop:
        keep = np.setdiff1d(np.arange(len(ye)), drop)
        Ck = {x: {key: v[:, keep] for key, v in d.items()} for x, d in isic.items()}
        tests["ISIC 2018 test without near-matches"] = (Ck, S4._boot_ext(len(keep), ye[keep], SEEDS),
                                                        {sp: ye[keep] for sp in S1.SPLITS}, S1.KS)
    nclass = lambda yt: int(max(v.max() for v in yt.values())) + 1
    levels = pd.DataFrame([dict(network=NAMES[x], test=test, ba=S22._ba(C, x, yt, nclass(yt), ks))
                           for test, (C, _, yt, ks) in tests.items() for x in NAMES])
    gains = pd.DataFrame([dict(comparison=f"{NAMES[a]} - {NAMES[b]}", test=test, **S22._cmp(Bx, C, a, b, ks))
                          for a, b in COMPS for test, (C, Bx, _, ks) in tests.items()])
    get = lambda a, b: gains[(gains.comparison == f"{NAMES[a]} - {NAMES[b]}") & (gains.test == "ISIC 2018 test")].iloc[0]
    h = {r: bool(get(*c).lo > 0) for r, c in zip(["U1", "U2", "U3", "K1", "K2"], COMPS)}
    rules = pd.DataFrame([dict(rule="U1", test="Unlabeled skin beats ImageNet only", holds=h["U1"]),
                          dict(rule="U2", test="Unlabeled skin + plants beats unlabeled skin", holds=h["U2"]),
                          dict(rule="U3", test="Unlabeled skin + plants beats plants alone", holds=h["U3"]),
                          dict(rule="K1", test="ImageNet + lighter plants beats plants alone", holds=h["K1"]),
                          dict(rule="K2", test="ImageNet + lighter plants beats ImageNet + Food-101",
                               holds=h["K2"])])
    skin_reading = ("Plants add something that unlabeled skin does not; the plant prior survives in-domain "
                    "self-supervision." if h["U2"] else
                    "Unlabeled skin gives at least what plants give, and plants add nothing on top." if h["U1"] else
                    "A short continued self-supervision on 10,015 skin images does not help this network with this "
                    "recipe.")
    keep_reading = ("Keeping ImageNet's features alongside a lighter plant stage adds more than any second network does."
                    if h["K1"] and h["K2"] else "The gain is the generic benefit of using two networks." if h["K1"]
                    else "Keeping ImageNet's features does not beat plants alone.")
    runs = pd.DataFrame([dict(network=a, seed=s, **{k: v for k, v in json.load(
        open(S1.OUT / B / "ckpt" / f"{a}_s{s}.json"))["log"][-1].items() if k != "sec"},
        collapsed=json.load(open(S1.OUT / B / "ckpt" / f"{a}_s{s}.json"))["collapsed"]) for a in SSL for s in SEEDS])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules), ("runs", runs)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    gains["txt"] = [f"{x.gain:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}] {x.cells}" for x in gains.itertuples()]
    order = list(tests)
    ov = pd.read_csv(OUT / "overlap.csv")
    L = ["Leaves to Lesions -- unlabeled skin images, and keeping ImageNet's features (DINO ViT-S, 6 seeds; tests "
         "fixed in pilot/8_unlabeled_images/plan_unlabeled_skin.md before any run).", "",
         f"Overlap check: {(ov.cosine >= 0.95).sum()} ISIC test images have a HAM10000 image at cosine >= 0.95 "
         f"(highest {ov.cosine.max():.3f}); none is clearly the same lesion by eye, and all {len(drop)} are dropped in "
         "the sensitivity analysis.", "",
         "Balanced accuracy (%), mean over k (ISIC and HAM10000 k = 5/20/50; PAD-UFES-20 and HIBA k = 5/20):\n",
         levels.pivot(index="network", columns="test", values="ba").reindex(list(NAMES.values()))[order].round(1)
         .to_string(), "",
         "Self-supervised runs at the end (teacher entropy as a share of the maximum; largest prototype share):\n",
         runs.to_string(index=False), "",
         "Paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS])[order].to_string(), "",
         "Pre-registered predictions (ISIC 2018 test):\n", rules.set_index("rule").to_string(), "",
         "Reading, unlabeled skin: " + skin_reading, "Reading, keeping ImageNet's features: " + keep_reading]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["overlap", "fetch", "smoke", "train", "features", "evaluate", "skin", "combos",
                                     "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        arm, seed = RUNS[a.task]
        train_ssl(arm, seed) if arm in SSL else S1.train(B, arm, seed)
    else:
        {"overlap": overlap, "fetch": fetch, "smoke": smoke, "features": features, "evaluate": evaluate, "skin": skin,
         "combos": combos, "summarize": summarize}[a.step]()
