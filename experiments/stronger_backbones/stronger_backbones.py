"""Does the plant gain hold for stronger backbones run at their own training resolution?

Each backbone is evaluated as released and after training on PlantVillage healthy vs diseased (the paper's plant
recipe at the backbone's resolution, seeds 0-5). Evaluation is frozen few-shot with the paper's protocol on HAM10000
(whose shots also score the ISIC 2018 test set), DDR, ChestX-ray14, PAD-UFES-20 and HIBA. A decision rule on
validation picks one eligible backbone. The tests and the decision rule were fixed
before any code.

Backbones:
  vitl_dinov2_518  DINOv2 ViT-L/14 at 518 px        eligible for the decision
  vitl_dinov3_512  DINOv3 ViT-L/16 at 512 px        eligible. Its weights are under the DINOv3 License (see fetch).
  vitl_clip        OpenAI CLIP ViT-L/14 at 224 px   eligible
  vitb_dinov2_518  DINOv2 ViT-B/14 at 518 px        the resolution check (the paper ran it at 224 px as vitb_dinov2)
  vitl_panderm     PanDerm at 224 px                a reference, whose plant networks already exist (outputs/plant_differences_at_higher_accuracy)
DINO ViT-S (vits_dino, 224 px) is the paper's reference. It is reported from its existing networks, and nothing is
retrained.

Steps:
  selftest            the decision rule and the prediction scoring on synthetic numbers (CPU, seconds)
  fetch               DINOv3's weights from timm's mirror, only with E12_ALLOW_DOWNLOAD=1. Accept the DINOv3 License
                      first.
  cache --task i      one test's images at 518 or 512 px (CPU; i in 0-11)
  train --task i      one backbone x seed on PlantVillage healthy vs diseased (GPU; i in 0-23)
  features --task i   one backbone x test, every condition (GPU; i in 0-29)
  evaluate --task i   one backbone x target, few-shot predictions. HAM10000 also predicts ISIC (CPU; i in 0-29)
  summarize           -> outputs/stronger_backbones/summary.txt (CPU)

Checkpoints and features go where the pipeline keeps them (S1.OUT, S4.OUT), under the new backbone names, and existing
ones are reused. PAD-UFES-20 and HIBA predictions, the tables and the manifests (code version, the hashes of this file
and of source_screen.py, configuration, environment) go to outputs/stronger_backbones.

E12_QUICK=1 runs a smoke test into outputs/stronger_backbones/quick. It trains each new backbone for two steps (checkpoints kept
only there), passes 16 images of each test through every backbone with a check against timm's own forward pass, and
runs the evaluation and summary on DINO ViT-S's existing networks with one split and two draws.
"""
import argparse
import hashlib
import itertools
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_EXP = Path(__file__).resolve().parents[1]
for _d in [_EXP.parent] + sorted(p for p in _EXP.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))) + [_EXP / "classifiers"]:
    sys.path.insert(0, str(_d))                  # common/, then every experiment folder
import source_screen as S1      # noqa: E402  (the paper's source training)
import credibility_checks as S4      # noqa: E402
import classifiers as E10    # noqa: E402  (target, save, Boot40, network)
from common import fewshot  # noqa: E402
from common.backbones import (imagenet_model, micro_batch, norm_stats, readouts, res, stage_features,  # noqa: E402
                              stages, transforms_at)
from common.bootstrap import isic_units  # noqa: E402
from common.data import (EVAL_TF, TARGETS, TRAIN_TF, cache_images as _cache_images, cpus, device, load_isic,  # noqa: E402
                         load_target, target_dir)
from common.features import extract as _extract  # noqa: E402
from common.fewshot import eval_job  # noqa: E402
from common.heads import C_LR, best_readout  # noqa: E402
from common.paths import OUT_S1, OUT_S4, ROOT, code_version  # noqa: E402
from common.splits import KS, REPEATS, SPLITS as ALL_SPLITS, make_splits  # noqa: E402

QUICK = os.environ.get("E12_QUICK") == "1"
OUT = ROOT / "outputs" / "stronger_backbones" / ("quick" if QUICK else "")
SOURCE = "plant_disease2"
SEEDS = [0, 1, 2, 3, 4, 5]
ELIGIBLE = ["vitl_dinov2_518", "vitl_dinov3_512", "vitl_clip"]
TRAIN_NETS = ["vitl_dinov2_518", "vitb_dinov2_518", "vitl_dinov3_512", "vitl_clip"]
NETS = ["vitl_dinov2_518", "vitl_dinov3_512", "vitl_clip", "vitb_dinov2_518", "vitl_panderm"]
REF = "vits_dino"
OLD_VITB = "vitb_dinov2"                       # the paper's DINOv2 ViT-B at 224 px (prediction A1)
DINOV3_REPO = "timm/vit_large_patch16_dinov3.lvd1689m"
TESTS = ["ham", "isic_test", "ddr", "cxr", "pad_ufes20", "hiba_derm"]
TARGETS = ["ham", "ddr", "cxr", "pad_ufes20", "hiba_derm"]          # the five with validation splits
OTHER_KS = [5, 20]                             # PAD-UFES-20 and HIBA, whose rarest classes allow only k = 5 and 20
NAMES = {"vitl_dinov2_518": "DINOv2 ViT-L/14, 518 px", "vitl_dinov3_512": "DINOv3 ViT-L/16, 512 px",
         "vitl_clip": "CLIP ViT-L/14, 224 px", "vitb_dinov2_518": "DINOv2 ViT-B/14, 518 px",
         "vitl_panderm": "PanDerm ViT-L/16, 224 px", REF: "DINO ViT-S/16, 224 px", OLD_VITB: "DINOv2 ViT-B/14, 224 px"}
LABEL = {"isic_test": "ISIC 2018 test", "ham": "HAM10000", "ddr": "DDR", "cxr": "ChestX", "pad_ufes20": "PAD-UFES-20",
         "hiba_derm": "HIBA"}
FT_MINUTES = {"vitl_clip": 3, "vitl_dinov3_512": 15, "vitl_dinov2_518": 19}   # per fine-tuning run
TIE = 0.5                                      # validation gaps under this go to the cheaper fine-tuning run
LEARNT = 0.75                                  # minimum final training accuracy on the source (the learning check)
N_QUICK = 16
SPLITS = ALL_SPLITS[:1] if QUICK else ALL_SPLITS
DRAWS = 2 if QUICK else REPEATS
CACHE_TASKS = [(t, r) for r in (518, 512) for t in TESTS]
RUNS = [(b, s) for b in TRAIN_NETS for s in SEEDS]
FEATURE_TASKS = [(b, t) for b in NETS for t in TESTS]
EVAL_TASKS = [(b, t) for b in NETS + [REF] for t in TARGETS]
CONFIG = dict(quick=QUICK, source=SOURCE, seeds=SEEDS, eligible=ELIGIBLE, res={b: res(b) for b in NETS},
              micro_batch={b: micro_batch(b) for b in TRAIN_NETS}, splits=SPLITS, draws=DRAWS, ks=KS,
              other_ks=OTHER_KS, c_lr=C_LR, tie=TIE, ft_minutes=FT_MINUTES, learnt=LEARNT, dinov3_repo=DINOV3_REPO)


# ---------------------------------------------------------------- files
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(step, task=None, **extra):
    """Save the code version, the hashes of this file and of source_screen.py (whose backbones and training it extends),
    the configuration and the environment with every output."""
    from importlib import metadata
    versions = {}
    for p in ["numpy", "scipy", "scikit-learn", "pandas", "torch", "torchvision", "timm", "joblib"]:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    m = dict(step=step, task=task, code_version=code_version(), script_sha256=sha256(__file__),
             screen_sha256=sha256(S1.__file__), config=CONFIG, python=platform.python_version(), packages=versions,
             host=platform.node(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             slurm_job=os.environ.get("SLURM_JOB_ID"), slurm_array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
             finished=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
    d = OUT / "manifests"
    d.mkdir(parents=True, exist_ok=True)
    name = step if task is None else f"{step}_{task}"
    json.dump(m, open(d / f"{name}.json", "w"), indent=1, default=str)


def index(t):
    return pd.read_csv((OUT_S1 if t in TARGETS else OUT_S4) / "cache" / f"{t}_index.csv")


def cache_path(t, r):
    return OUT / "cache" / f"{t}_u8_{r}.npy"


def images(t, r):
    """A test's index and uint8 images (N x 3 x r x r), from the pipeline's 224-px caches or from this script's own
    caches at 518 and 512 px (the first N_QUICK images in the smoke test)."""
    if r == 224:
        return load_target(t) if t in TARGETS else load_isic(t)
    tab = index(t)
    return (tab.head(N_QUICK) if QUICK else tab), np.load(cache_path(t, r), mmap_mode="r")


def feats_path(b, t, c):
    return target_dir(b, t) / f"feats_{c}.npz"


def preds_path(b, t, c):
    """HAM10000, DDR and ChestX predictions are kept with the pipeline's, PAD-UFES-20 and HIBA ones in stronger_backbones."""
    return (OUT_S1 if t in TARGETS else OUT) / b / t / f"preds_{c}.npz"


def conds(b, t=None):
    """The conditions, as released and then the plant seeds. For DINO ViT-S, only the existing ones."""
    cs = ["imagenet"] + [f"{SOURCE}_s{s}" for s in SEEDS]
    return [c for c in cs if feats_path(b, t, c).exists()] if b == REF else cs


def fetched(b):
    """Whether backbone b's weights are on disk. Only DINOv3's need fetching, into the shared Hugging Face cache."""
    if b != "vitl_dinov3_512":
        return True
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(DINOV3_REPO, "model.safetensors"), str)


# ---------------------------------------------------------------- steps
def fetch():
    if os.environ.get("E12_ALLOW_DOWNLOAD") != "1":
        raise SystemExit("fetch downloads DINOv3's weights, which are under the DINOv3 License. Accept it, then run "
                         "with E12_ALLOW_DOWNLOAD=1")
    m = imagenet_model("vitl_dinov3_512")
    n = sum(p.numel() for p in m.parameters())
    print(f"vitl_dinov3_512: {n / 1e6:.0f}M parameters, in the cache: {fetched('vitl_dinov3_512')}", flush=True)
    manifest("fetch", parameters=n)


def train(task):
    b, s = RUNS[task]
    if not fetched(b):
        if QUICK:
            print(f"{b}: skipped, its weights are not fetched", flush=True); return
        raise SystemExit(f"{b}: its weights are not fetched (run the fetch step first)")
    t0 = time.time()
    if QUICK:
        S1.train(b, SOURCE, s, steps=2, ckpt_dir=OUT / "ckpt" / b)
    else:
        S1.train(b, SOURCE, s)
    manifest("train", task, backbone=b, seed=s, seconds=round(time.time() - t0))


@torch.no_grad()
def check_features(b, t):
    """Smoke test: N_QUICK images through the network as released. The CLS token of stage_features must match
    timm's own forward_features, and the patch readouts must have the backbone's width."""
    dev = device()
    _, ims = images(t, res(b))
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).to(dev) for v in norm_stats(b))
    x = (torch.from_numpy(np.array(ims[:N_QUICK])).to(dev).float().div_(255) - mean) / std
    m = imagenet_model(b).eval().to(dev)
    t0 = time.time()
    f = stage_features(b, m, x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sec = time.time() - t0
    ref = m.forward_features(x)[:, 0]
    diff = float((f["cls"] - ref).abs().max() / ref.abs().max())
    widths = {k: tuple(v.shape) for k, v in f.items()}
    print(f"{b} {t}: input {tuple(x.shape)}, readouts {widths}, {1000 * sec / len(x):.0f} ms an image, "
          f"CLS against timm's forward_features: {diff:.1e}", flush=True)
    assert set(f) == set(readouts(b)) - {"cat"} and diff < 1e-4, (set(f), diff)
    manifest("features", FEATURE_TASKS.index((b, t)), backbone=b, test=t, cls_difference=diff,
             ms_per_image=1000 * sec / len(x))


def features(task):
    b, t = FEATURE_TASKS[task]
    if not fetched(b):
        if QUICK:
            print(f"{b}: skipped, its weights are not fetched", flush=True); return
        raise SystemExit(f"{b}: its weights are not fetched (run the fetch step first)")
    if QUICK:
        return check_features(b, t)
    t0 = time.time()
    extract(b, t, conds(b, t))
    manifest("features", task, backbone=b, test=t, seconds=round(time.time() - t0))


def other_splits(t):
    """Labels, groups, classes and splits of PAD-UFES-20 or HIBA, with their own k values, as stronger_networks.skin
    makes them."""
    tab = index(t)
    y, g = tab["y"].values, tab["group"].values
    return y, g, int(y.max()) + 1, make_splits(y, g, int(y.max()) + 1, ks=OTHER_KS)


def evaluate_other(b, t, cs):
    """fewshot.evaluate for PAD-UFES-20 and HIBA, keeping the validation accuracies, into stronger_backbones."""
    from joblib import Parallel, delayed
    y, _, nc, splits = other_splits(t)
    splits = {sp: dict(splits[sp], shots={k: v[:DRAWS] for k, v in splits[sp]["shots"].items()}) for sp in SPLITS}
    todo = [c for c in cs if not preds_path(b, t, c).exists()]
    jobs = [(c, r) for c in todo for r in readouts(b)]
    out = Parallel(n_jobs=cpus(), verbose=2)(
        delayed(eval_job)(feats_path(b, t, c), b, c, r, splits, y, nc, OTHER_KS) for c, r in jobs)
    per = {}
    for c, res in out:
        per.setdefault(c, {}).update(res)
    for c, res in per.items():
        for sp in SPLITS:
            res[f"split|{sp}|te"] = splits[sp]["te"]
        E10.save(preds_path(b, t, c), res)


def evaluate(task):
    b, t = EVAL_TASKS[task]
    cs = conds(b, t)
    t0 = time.time()
    if t not in TARGETS:
        evaluate_other(b, t, cs)
    elif QUICK:
        print(f"{b} {t}: the smoke test evaluates only PAD-UFES-20 and HIBA", flush=True); return
    else:
        fewshot.evaluate_target(b, t, cs)
        if t == "ham":                                 # the ISIC 2018 test set, from the same HAM10000 shots
            fewshot.external_ham(b, [c for c in cs if feats_path(b, "isic_test", c).exists()])
    manifest("evaluate", task, backbone=b, test=t, conditions=cs, seconds=round(time.time() - t0))


# ---------------------------------------------------------------- scoring
def test_data(t):
    """Test labels and resampling units per split, the number of classes and the k values. ISIC has the same 1,512
    images for every split, resampled by lesion (isic_units)."""
    if t == "isic_test":
        ye = load_isic("isic_test")[0]["y"].values
        u, _ = isic_units()
        return {sp: ye for sp in SPLITS}, {sp: u for sp in SPLITS}, 7, KS
    y, g, nc, splits = E10.target(t) if t in TARGETS else other_splits(t)
    return ({sp: y[splits[sp]["te"]] for sp in SPLITS}, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in SPLITS},
            nc, KS if t in TARGETS else OTHER_KS)


def scored(b, t, c, yte, ks):
    """Correctness (draws x test images) per (split, k) at the readout chosen on validation, and that readout's mean
    validation accuracy. ISIC uses fewshot.external's 'best' predictions (the readout chosen with the HAM10000 shots)
    and has no validation of its own."""
    if t == "isic_test":
        E = np.load(OUT_S4 / b / "isic_test" / f"ext_{c}.npz")
        return {(sp, k): E[f"best|{sp}|{k}"][:DRAWS] == yte[sp][None] for sp in SPLITS for k in ks}, None
    Z = np.load(preds_path(b, t, c))
    C, V = {}, {}
    for sp, k in itertools.product(SPLITS, ks):
        assert len(Z[f"split|{sp}|te"]) == len(yte[sp])
        r = best_readout(Z, readouts(b), sp, k, draws=DRAWS)
        C[sp, k] = Z[f"{r}|{sp}|{k}|test_pred"][:DRAWS] == yte[sp][None]
        V[sp, k] = float(Z[f"{r}|{sp}|{k}|val_ba"][:DRAWS].mean())
    return C, V


def done(b, t, c):
    return (OUT_S4 / b / "isic_test" / f"ext_{c}.npz" if t == "isic_test" else preds_path(b, t, c)).exists()


def level(C, yte, nc, ks):
    """Balanced accuracy (%), mean over draws, splits and k."""
    return 100 * np.mean([np.mean([C[sp, k][:, yte[sp] == c].mean() for c in range(nc)]) for sp in SPLITS for k in ks])


def decide(score, cost=FT_MINUTES, tie=TIE):
    """Among the backbones within `tie` points of the best validation score, the one with the cheapest fine-tuning run
    wins."""
    best = max(score.values())
    return min([b for b in score if best - score[b] < tie], key=lambda b: (cost.get(b, np.inf), -score[b]))


def verdicts(lv, gn, cmp_, winner, nets, eligible):
    """Score the pre-registered predictions and their scoring addendum. lv[(network, family, test)] is a level,
    gn[(network, test)] a plant gain row, and cmp_[name] the comparison rows of A1 and A2."""
    rows = []

    def add(p, claim, holds, value):
        rows.append(dict(prediction=p, claim=claim, holds=holds, value=value))
    a1 = cmp_.get("A1")
    add("A1", "DINOv2 ViT-B as released gains at least 2 points on ISIC at 518 px over 224 px (CI above 0)",
        None if a1 is None else bool(a1["gain"] >= 2 and a1["lo"] > 0),
        "not run" if a1 is None else f"{a1['gain']:+.2f} [{a1['lo']:+.2f}, {a1['hi']:+.2f}]")
    a2 = {b: cmp_.get(f"A2|{b}") for b in eligible}
    pan = lv.get(("vitl_panderm", "imagenet", "isic_test"))
    rivals = [v for (b, f, t), v in lv.items() if t == "isic_test" and b != "vitl_panderm"]
    best = max(rivals) if rivals else None
    ok2 = None if None in a2.values() or pan is None else bool(all(r["gain"] >= 3 for r in a2.values()) and pan > best)
    add("A2", "each eligible ViT-L as released beats DINO ViT-S (ImageNet) on ISIC by >= 3 points, and PanDerm as "
        "released beats every other network on ISIC, as released or after plants", ok2,
        "; ".join(f"{b}: {'not run' if r is None else format(r['gain'], '+.2f')}" for b, r in a2.items())
        + f"; PanDerm {'not run' if pan is None else format(pan, '.2f')}, best other "
        + ("-" if best is None else format(best, ".2f")))
    g3 = {b: gn.get((b, "isic_test")) for b in eligible}
    add("A3", "each eligible backbone's plant gain on ISIC has a CI above 0 and is at most +2.0",
        None if None in g3.values() else bool(all(r["lo"] > 0 and r["gain"] <= 2 for r in g3.values())),
        "; ".join(f"{b}: {'not run' if r is None else format(r['gain'], '+.2f')}" for b, r in g3.items()))
    g4 = {(b, t): gn.get((b, t)) for b in nets for t in ("ddr", "cxr")}
    add("A4", "on DDR and ChestX every backbone's plant gain is within +-0.5 points",
        None if None in g4.values() else bool(all(abs(r["gain"]) <= 0.5 for r in g4.values())),
        "; ".join(f"{b} {t}: {'not run' if r is None else format(r['gain'], '+.2f')}" for (b, t), r in g4.items()))
    rel = {b: lv.get((b, "imagenet", "isic_test")) for b in nets}
    g5 = {b: gn.get((b, "isic_test")) for b in nets}
    ok5 = None if None in rel.values() or None in g5.values() else bool(
        max(rel, key=rel.get) == min(g5, key=lambda b: g5[b]["gain"]))
    add("A5", "the backbone with the highest as-released ISIC accuracy has the smallest plant gain on ISIC", ok5,
        "not run" if ok5 is None else f"highest as released: {max(rel, key=rel.get)}; smallest gain: "
        f"{min(g5, key=lambda b: g5[b]['gain'])}")
    add("A6", "the winner is DINOv2 ViT-L or DINOv3 ViT-L, not CLIP ViT-L",
        None if winner is None else winner in ("vitl_dinov2_518", "vitl_dinov3_512"), str(winner))
    return pd.DataFrame(rows)


def learning(b):
    """Final training accuracy of each plant run (healthy-vs-diseased PlantVillage keeps no held-out set)."""
    d = OUT / "ckpt" / b if QUICK else OUT_S1 / b / "ckpt"
    rows = []
    for s in SEEDS:
        f = d / f"{SOURCE}_s{s}.json"
        if f.exists():
            j = json.load(open(f))
            rows.append(dict(network=b, seed=s, train_acc=j["log"][-1]["train_acc"], heldout_ba=j.get("heldout_ba"),
                             steps=j["steps"], sec=sum(e["sec"] for e in j["log"])))
    return rows


def summarize():
    """Tables, the decision and the predictions. The smoke test scores DINO ViT-S's existing networks as if eligible."""
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    nets = [REF] if QUICK else NETS                    # the backbones run here
    eligible = [REF] if QUICK else ELIGIBLE
    shown = [REF] if QUICK else NETS + [REF, OLD_VITB]
    data = {t: test_data(t) for t in TESTS}
    boots = {}

    def boot(t, seeds):
        key = (t, tuple(seeds) if seeds else None)
        if key not in boots:
            yte, gidx, nc, _ = data[t]
            boots[key] = E10.Boot40(yte, gidx, nc, seeds=seeds, shared=t == "isic_test")
        return boots[key]

    def row(t, seeds, diff):
        g, lo, hi, cells = boot(t, seeds).gain(diff)
        return dict(gain=100 * g, lo=100 * lo, hi=100 * hi, cells=f"{sum(x > 0 for x in cells)}/{len(cells)}")

    C, V, lv, gn, seeds_of = {}, {}, {}, {}, {}
    for b in shown:
        for t in TESTS:
            yte, _, nc, ks = data[t]
            cs = [c for c in (["imagenet"] if b == OLD_VITB else conds(b, t)) if done(b, t, c)]
            if "imagenet" not in cs:
                continue
            for c in cs:
                C[b, c, t], V[b, c, t] = scored(b, t, c, yte, ks)
            lv[b, "imagenet", t] = level(C[b, "imagenet", t], yte, nc, ks)
            ss = [s for s in SEEDS if f"{SOURCE}_s{s}" in cs]
            if ss:
                seeds_of[b, t] = ss
                lv[b, SOURCE, t] = np.mean([level(C[b, f"{SOURCE}_s{s}", t], yte, nc, ks) for s in ss])
                gn[b, t] = row(t, ss, lambda s, sp, b=b, t=t, ks=ks: np.mean(
                    [C[b, f"{SOURCE}_s{s}", t][sp, k].mean(0) - C[b, "imagenet", t][sp, k].mean(0) for k in ks], 0))
    cmp_ = {}
    ks_i = data["isic_test"][3]
    pair = lambda a, b: (lambda s, sp: np.mean([C[a, "imagenet", "isic_test"][sp, k].mean(0)
                                                - C[b, "imagenet", "isic_test"][sp, k].mean(0) for k in ks_i], 0))
    if not QUICK and all((x, "imagenet", "isic_test") in C for x in ("vitb_dinov2_518", OLD_VITB)):
        cmp_["A1"] = row("isic_test", None, pair("vitb_dinov2_518", OLD_VITB))
    for b in eligible:
        if b != REF and (b, "imagenet", "isic_test") in C and (REF, "imagenet", "isic_test") in C:
            cmp_[f"A2|{b}"] = row("isic_test", None, pair(b, REF))
    # decision score: the plant-trained network's validation accuracy over splits and k, then seeds, then targets
    val = {}
    for b in [x for x in shown if x != OLD_VITB]:
        per = {}
        for t in TARGETS:
            ss = seeds_of.get((b, t), [])
            if ss:
                per[t] = np.mean([np.mean(list(V[b, f"{SOURCE}_s{s}", t].values())) for s in ss])
        rel = {t: np.mean(list(V[b, "imagenet", t].values())) for t in TARGETS if (b, "imagenet", t) in V}
        val[b] = dict(per=per, plants=100 * np.mean(list(per.values())) if len(per) == len(TARGETS) else None,
                      released=100 * np.mean(list(rel.values())) if len(rel) == len(TARGETS) else None)
    score = {b: val[b]["plants"] for b in eligible if val.get(b, {}).get("plants") is not None}
    winner = decide(score) if score else None
    verdict = verdicts(lv, gn, cmp_, winner, nets, eligible)
    learn = pd.DataFrame([r for b in (TRAIN_NETS if QUICK else TRAIN_NETS + ["vitl_panderm"]) for r in learning(b)])

    # ---- tables
    names = {**NAMES}
    levels = pd.DataFrame([dict(network=names[b], test=LABEL[t], as_released=lv[b, "imagenet", t],
                                plants=lv.get((b, SOURCE, t)), seeds=len(seeds_of.get((b, t), [])))
                           for b in shown for t in TESTS if (b, "imagenet", t) in lv])
    gains = pd.DataFrame([dict(network=names[b], test=LABEL[t], **r) for (b, t), r in gn.items()])
    comps = pd.DataFrame([dict(comparison=k, **r) for k, r in cmp_.items()])
    valid = pd.DataFrame([dict(network=names[b], eligible=b in eligible, plants=v["plants"], as_released=v["released"],
                               **{LABEL[t]: 100 * x for t, x in v["per"].items()}) for b, v in val.items()])
    for name, df in [("levels", levels), ("gains", gains), ("comparisons", comps), ("validation", valid),
                     ("verdict", verdict), ("learning", learn)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    cell = lambda r: f"{r['gain']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"
    order = [LABEL[t] for t in TESTS]
    unit_desc = isic_units()[1]
    L = ["Leaves to Lesions -- stronger backbones at their training resolution (tests fixed in "
         "a written plan before any code)." + (" SMOKE TEST: one split, two draws." if QUICK
                                                                     else ""),
         "Exploratory except the predictions and the decision rule, which were pre-registered.",
         f"Few-shot: frozen features, logistic regression (C = {C_LR}), k = {KS} (PAD-UFES-20 and HIBA {OTHER_KS}), "
         f"{DRAWS} draws, {len(SPLITS)} grouped splits, balanced accuracy; ISIC intervals resample {unit_desc}.", "",
         "1. Balanced accuracy (%), mean over k: as released / after healthy-vs-diseased plants (mean over seeds):\n",
         levels.assign(cell=[f"{r.as_released:.1f} / " + ("-" if pd.isna(r.plants) else f"{r.plants:.1f}")
                             for r in levels.itertuples()])
         .pivot(index="network", columns="test", values="cell").reindex(columns=order).to_string(), "",
         "2. Plant gain (points, plants minus as released, mean over k, 95% CI):\n",
         (gains.assign(cell=[cell(r) for _, r in gains.iterrows()]).pivot(index="network", columns="test",
                                                                          values="cell").reindex(columns=order)
          .to_string() if len(gains) else "(none)"), "",
         "3. The comparisons of A1 and A2 on ISIC (as released, no training seeds):\n",
         comps.assign(cell=[cell(r) for _, r in comps.iterrows()])[["comparison", "cell"]].to_string(index=False)
         if len(comps) else "(none)", "",
         "4. The decision (validation only): mean validation balanced accuracy of the plant-trained network over seeds, "
         "splits and k, then over the five targets:\n",
         valid.round(2).to_string(index=False), "",
         f"Winner: {winner} ({names.get(winner, '-')})" + ("" if winner is None else
                                                           f"; ties within {TIE} points go to the cheaper fine-tuning "
                                                           f"run {FT_MINUTES}"), "",
         "5. Learning check (final training accuracy on the source, needs >= "
         f"{LEARNT}):\n", (learn.groupby("network").train_acc.agg(["min", "mean"]).round(3).to_string()
                           if len(learn) else "(none)"), "",
         "6. Predictions (pre-registered):\n", verdict.to_string(index=False)]
    text = "\n".join(L)
    (OUT / "summary.txt").write_text(text)
    print(text)
    manifest("summarize", winner=winner, seconds=round(time.time() - t0))


# ---------------------------------------------------------------- self-test
def selftest():
    """The decision rule, the prediction scoring and the task lists, on synthetic numbers."""
    assert len(CACHE_TASKS) == 12 and len(RUNS) == 24 and len(FEATURE_TASKS) == 30 and len(EVAL_TASKS) == 30
    assert [res(b) for b in NETS] == [518, 512, 224, 518, 224] and res(REF) == 224
    assert stages("vitl_dinov3_512") == ["b12", "b18", "b24"] and stages("vitb_dinov2_518") == ["b6", "b9", "b12"]
    assert micro_batch("vitl_clip") == 8 and micro_batch("vitl_dinov2_518") == 4 and micro_batch(REF) is None
    tr, ev = transforms_at("vitl_dinov2_518")
    assert tr.transforms[0].size == (518, 518) and ev.transforms[1].size == (518, 518)
    assert transforms_at("vitl_clip") == (TRAIN_TF, EVAL_TF)
    # the decision: the best wins unless a cheaper backbone is within TIE points of it
    assert decide({"vitl_dinov2_518": 50.0, "vitl_dinov3_512": 49.0, "vitl_clip": 48.0}) == "vitl_dinov2_518"
    assert decide({"vitl_dinov2_518": 50.0, "vitl_dinov3_512": 49.0, "vitl_clip": 49.6}) == "vitl_clip"
    assert decide({"vitl_dinov2_518": 50.0, "vitl_dinov3_512": 49.7, "vitl_clip": 40.0}) == "vitl_dinov3_512"
    # the predictions on made-up numbers: A3, A4 and A5 hold, A6 fails
    nets, el = NETS, ELIGIBLE
    g = lambda x, lo=0.1: dict(gain=x, lo=lo, hi=x + 1, cells="30/30")
    lv = {(b, "imagenet", "isic_test"): v for b, v in zip(nets, [55, 56, 57, 52, 60])}
    lv.update({(b, SOURCE, "isic_test"): v + 1 for (b, _, _), v in list(lv.items())})
    lv[REF, "imagenet", "isic_test"] = 50.7
    gn = {(b, "isic_test"): g(x) for b, x in zip(nets, [1.5, 1.2, 1.0, 3.0, 0.3])}
    gn.update({(b, t): g(0.1, -0.3) for b in nets for t in ("ddr", "cxr")})
    cmp_ = {"A1": g(2.5, 1.0), **{f"A2|{b}": g(4.0, 2.0) for b in el}, "A2|vitl_clip": g(2.0, 0.5)}
    holds = lambda: verdicts(lv, gn, cmp_, "vitl_clip", nets, el).set_index("prediction").holds.to_dict()
    assert holds() == {"A1": True, "A2": False, "A3": True, "A4": True, "A5": True, "A6": False}, holds()
    cmp_["A2|vitl_clip"] = g(3.5, 1.0)
    assert holds()["A2"]                               # PanDerm's 60 beats every other network (58 at most)
    lv["vitl_clip", SOURCE, "isic_test"] = 61.0
    assert not holds()["A2"]                           # ... until a plant-trained network passes it
    gn["vitl_clip", "ddr"] = g(0.6)
    assert not holds()["A4"]
    print("selftest passed", flush=True)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
def cache(task):
    """Cache one test's images at r px with the pipeline's preprocessing (resize the shorter side, centre crop). The
    images are the originals listed in the pipeline's index, in its order."""
    t, r = CACHE_TASKS[task]
    dst = cache_path(t, r)
    if dst.exists():
        print("exists:", dst); return
    tab = index(t).head(N_QUICK) if QUICK else index(t)
    dst.parent.mkdir(parents=True, exist_ok=True)
    i = _cache_images(list(zip(tab["path"], tab["y"])), dst, 64, r)
    print(f"{t} at {r} px: cached {i} images", flush=True)
    manifest("cache", task, test=t, res=r, images=i)


def extract(b, t, cs):
    """common.features.extract at the backbone's resolution, in batches of 32 above 224 px."""
    tab, ims = images(t, res(b))
    _extract(b, f"{b} {t}", cs, tab, ims, target_dir(b, t), E10.network, 256 if res(b) == 224 else 32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["selftest", "fetch", "cache", "train", "features", "evaluate", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step in ("cache", "train", "features", "evaluate"):
        {"cache": cache, "train": train, "features": features, "evaluate": evaluate}[a.step](a.task)
    else:
        {"selftest": selftest, "fetch": fetch, "summarize": summarize}[a.step]()
