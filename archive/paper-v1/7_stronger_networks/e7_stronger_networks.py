"""The stronger-model comparison, asking whether the plant gain matters in practice.

The tests and decision rules were fixed before any run. Every network is tested
frozen and few-shot at 224 px, with the usual protocol:
  vits_dino    DINO ViT-S: ImageNet-only, and PlantVillage healthy vs diseased (plant_disease2; existing networks)
  vitb_dinov2  DINOv2 ViT-B/14: as it comes, and after PlantVillage (38 classes, 5,400 images, 6 seeds)
  vitl_dinov2  DINOv2 ViT-L/14, as it comes
  vitl_clip    OpenAI CLIP ViT-L/14, as it comes
  vitl_monet   MONET (CLIP ViT-L/14 trained on dermatology literature; suinleelab/monet, CC BY-NC-SA 4.0), as it comes
Steps (SLURM jobs in longleaf/7_stronger_networks/stronger_networks/):
  fetch            download the weights; check the Hugging Face CLIP conversion against timm's OpenAI CLIP (CPU)
  train --task i   DINOv2 ViT-B on PlantVillage, one seed (GPU; i in 0-5)
  features         every network on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             correctness on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  summarize        -> pilot/out_s22/summary.txt (CPU)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
from common.heads import best_readout  # noqa: E402
from common.bootstrap import _get, compare as _cmp, level as _level  # noqa: E402

OUT = P.ROOT / "pilot" / "out_s22"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
NETS = {"vits_dino": ["imagenet", "plant_disease2"], "vitb_dinov2": ["imagenet", "plant"],
        "vitl_dinov2": ["imagenet"], "vitl_clip": ["imagenet"], "vitl_monet": ["imagenet"]}
NEW = ["vitb_dinov2", "vitl_dinov2", "vitl_clip", "vitl_monet"]
NAMES = {("vits_dino", "imagenet"): "DINO ViT-S", ("vits_dino", "plant_disease2"): "DINO ViT-S + PlantVillage",
         ("vitb_dinov2", "imagenet"): "DINOv2 ViT-B", ("vitb_dinov2", "plant"): "DINOv2 ViT-B + PlantVillage",
         ("vitl_dinov2", "imagenet"): "DINOv2 ViT-L", ("vitl_clip", "imagenet"): "CLIP ViT-L",
         ("vitl_monet", "imagenet"): "MONET (dermatology CLIP ViT-L)"}
COMPS = [(("vitl_dinov2", "imagenet"), ("vits_dino", "plant_disease2")),     # Q1
         (("vitl_clip", "imagenet"), ("vits_dino", "plant_disease2")),       # Q1
         (("vitb_dinov2", "plant"), ("vitb_dinov2", "imagenet")),            # Q2
         (("vitl_monet", "imagenet"), ("vitl_clip", "imagenet")),            # Q3
         (("vits_dino", "plant_disease2"), ("vits_dino", "imagenet")),       # the original gain
         (("vitb_dinov2", "imagenet"), ("vits_dino", "plant_disease2")),
         (("vitl_monet", "imagenet"), ("vits_dino", "plant_disease2")),
         (("vitl_monet", "imagenet"), ("vitl_dinov2", "imagenet"))]
SKIN_TESTS = ["pad_ufes20", "hiba_derm"]
LEARNT = 0.75


def conds(b):
    return [f for f in NETS[b] if f == "imagenet"] + [f"{f}_s{t}" for f in NETS[b] if f != "imagenet" for t in SEEDS]


# ---------------------------------------------------------------- weights
def fetch():
    """Download every network's weights into the shared cache, then check the Hugging Face CLIP conversion used for
    MONET. OpenAI CLIP ViT-L/14 loaded from its Hugging Face checkpoint must give timm's OpenAI CLIP features."""
    import timm
    import torch
    for b in NEW:
        m = S1.imagenet_model(b)
        print(b, f"{sum(p.numel() for p in m.parameters()) / 1e6:.0f}M parameters", flush=True)
    ref = timm.create_model("vit_large_patch14_clip_quickgelu_224.openai", pretrained=True, num_classes=0).eval()
    hf = timm.create_model("vit_large_patch14_clip_quickgelu_224", pretrained=False, num_classes=0).eval()
    hf.load_state_dict(S1.hf_clip_vision("openai/clip-vit-large-patch14"))
    _, images = S1.load_target("ham")
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in S1.norm_stats("vitl_clip"))
    x = (torch.from_numpy(np.array(images[:8])).float().div(255) - mean) / std
    with torch.no_grad():
        a, c = S1.stage_features("vitl_clip", ref, x), S1.stage_features("vitl_clip", hf, x)
    diff = max(float((a[k] - c[k]).abs().max() / a[k].abs().max()) for k in a)
    print(f"Hugging Face CLIP conversion: largest relative difference from timm's OpenAI CLIP {diff:.2e}", flush=True)
    assert diff < 1e-3, "the Hugging Face CLIP conversion does not reproduce OpenAI CLIP"


# ---------------------------------------------------------------- evaluation
def features():
    for b in NEW:
        for t in ["ham", "isic_test"] + SKIN_TESTS:
            S4.extract_conditions(b, t, conds(b))
    for t in SKIN_TESTS:                               # DINO ViT-S on the other skin sets: already there from earlier
        S4.extract_conditions("vits_dino", t, conds("vits_dino"))


def evaluate():
    for b in NEW:
        S4.evaluate_conditions(b, "ham", conds(b))
        S4.external(b, conds(b))


def correct_ham(b, c, yte):
    """Correctness (draws x test images) at the readout chosen on validation (e1_screen.py's rule), for any network."""
    S = np.load(S1.OUT / b / "ham" / f"preds_{c}.npz")
    out = {}
    for sp, k in itertools.product(S1.SPLITS, S1.KS):
        r = best_readout(S, S1.readouts(b), sp, k)
        out[sp, k] = S[f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]
    return out


def skin():
    """Correctness of every network on PAD-UFES-20 and HIBA (as e6_other_lesion_targets.py), saved for the summary."""
    from joblib import Parallel, delayed
    import e6_other_lesion_targets as G
    S1.KS = G.KS                                     # make_splits draws shots for the module's k values
    OUT.mkdir(parents=True, exist_ok=True)
    for t in SKIN_TESTS:
        tab = pd.read_csv(S4.OUT / "cache" / f"{t}_index.csv")
        y, g = tab.y.values, tab.group.values
        nc = int(y.max()) + 1
        splits = S1.make_splits(y, g, nc)
        jobs = [(b, c, r) for b in NETS for c in conds(b) for r in S1.readouts(b)]
        out = Parallel(n_jobs=S1.cpus(), verbose=2)(
            delayed(S1._eval_job)(S4.OUT / b / t / f"feats_{c}.npz", b, c, r, splits, y, nc, G.KS)
            for b, c, r in jobs)
        res = {}
        for (b, c, r), (_, rr) in zip(jobs, out):
            res.setdefault((b, c), {}).update(rr)
        yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
        arr = {}
        for (b, c), S in res.items():
            for sp, k in itertools.product(S1.SPLITS, G.KS):
                r = best_readout(S, S1.readouts(b), sp, k)
                arr[f"{b}|{c}|{sp}|{k}"] = S[f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]
        np.savez_compressed(OUT / f"correct_{t}.npz", **arr,
                            **{f"y|{sp}": yte[sp] for sp in S1.SPLITS},
                            **{f"g|{sp}": pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS})


def summarize():
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    ham, isic = {}, {}
    for b in NETS:
        for c in conds(b):
            ham[b, c] = correct_ham(b, c, yte)
            E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
            isic[b, c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"ISIC 2018 test": (isic, S4._boot_ext(len(ye), ye, SEEDS), {sp: ye for sp in S1.SPLITS}, S1.KS),
             "HAM10000": (ham, S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7,
                                        SEEDS), yte, S1.KS)}
    import e6_other_lesion_targets as G
    for t in SKIN_TESTS:
        Z = np.load(OUT / f"correct_{t}.npz")
        yt = {sp: Z[f"y|{sp}"] for sp in S1.SPLITS}
        C = {(b, c): {(sp, k): Z[f"{b}|{c}|{sp}|{k}"] for sp in S1.SPLITS for k in G.KS}
             for b in NETS for c in conds(b)}
        nc = int(max(v.max() for v in yt.values())) + 1
        tests[{"pad_ufes20": "PAD-UFES-20", "hiba_derm": "HIBA"}[t]] = (
            C, S4.BootS(yt, {sp: Z[f"g|{sp}"] for sp in S1.SPLITS}, nc, SEEDS), yt, G.KS)
    levels = pd.DataFrame([dict(network=NAMES[x], test=test, ba=_ba(C, x, yt, int(max(v.max() for v in yt.values()))
                                                                     + 1, ks))
                           for test, (C, _, yt, ks) in tests.items() for x in NAMES])
    gains = pd.DataFrame([dict(comparison=f"{NAMES[a]} - {NAMES[b]}", test=test, **_cmp(Bx, C, a, b, ks))
                          for a, b in COMPS for test, (C, Bx, _, ks) in tests.items()])
    learn = pd.DataFrame([dict(seed=t, train_acc=json.load(open(S1.OUT / "vitb_dinov2" / "ckpt" / f"plant_s{t}.json"))
                               ["log"][-1]["train_acc"]) for t in SEEDS])     # the 38-class source has no held-out set
    learnt = bool(learn.train_acc.mean() >= LEARNT)
    get = lambda a, b: gains[(gains.comparison == f"{NAMES[a]} - {NAMES[b]}") & (gains.test == "ISIC 2018 test")].iloc[0]
    q1 = [get(a, b) for a, b in COMPS[:2]]
    q2, q3 = get(*COMPS[2]), get(*COMPS[3])
    rules = pd.DataFrame([
        dict(rule="Q1", test="DINOv2 ViT-L and CLIP ViT-L each beat DINO ViT-S + PlantVillage",
             holds=all(r.lo > 0 for r in q1)),
        dict(rule="Q2", test="PlantVillage adds less than 1 point to DINOv2 ViT-B", holds=learnt and q2.gain < 1.0),
        dict(rule="Q3", test="MONET beats CLIP ViT-L", holds=bool(q3.lo > 0))]).set_index("rule")
    adds = learnt and q2.gain >= 1.0 and q2.lo > 0
    keeps_up = all(-r.hi > -1.0 for r in q1)          # lower bound of (ViT-S + plant - large model) = -(upper bound)
    reading = ("Yes, it adds to strong models: PlantVillage gives DINOv2 ViT-B at least +1 point." if adds else
               "Yes, for small models: DINO ViT-S + PlantVillage is within 1 point of both large general models."
               if keeps_up else
               "No: a stronger model beats it; the plant result is a finding about transfer, not a practical tool.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules.reset_index()), ("learnability", learn)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    gains["txt"] = [f"{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] {r.cells}" for r in gains.itertuples()]
    order = list(tests)
    L = ["Leaves to Lesions -- the stronger-model comparison: does the plant gain matter in practice? (frozen, 224 px; "
         "tests fixed in pilot/7_stronger_networks/plan_stronger_networks.md before any run).", "",
         "Balanced accuracy (%), mean over k (ISIC and HAM10000 k = 5/20/50; PAD-UFES-20 and HIBA k = 5/20):\n",
         levels.pivot(index="network", columns="test", values="ba").reindex(list(NAMES.values()))[order].round(1)
         .to_string(), "",
         "DINOv2 ViT-B on PlantVillage, final training accuracy: " + ", ".join(f"{v:.3f}" for v in learn.train_acc),
         "",
         "Paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS])[order].to_string(), "",
         "Pre-registered predictions (ISIC 2018 test):\n", rules.to_string(), "",
         "Does the plant gain matter in practice? " + reading]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# The settings are read at call time, since other scripts reassign some of them.
def _ba(C, x, yte, nc, ks):
    """Balanced accuracy (%), mean over draws, splits, k and seeds."""
    return _level(C, x, yte, nc, ks, SEEDS, S1.SPLITS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "train", "features", "evaluate", "skin", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        S1.train("vitb_dinov2", "plant", SEEDS[a.task])
    else:
        {"fetch": fetch, "features": features, "evaluate": evaluate, "skin": skin, "summarize": summarize}[a.step]()
