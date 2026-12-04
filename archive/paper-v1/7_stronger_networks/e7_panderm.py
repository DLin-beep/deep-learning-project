"""Does a dermatology foundation model, PanDerm, beat our best plant-trained result?

PanDerm is tested as it comes and after PlantVillage, against the plant-trained CLIP ViT-L + MONET pair. The tests and
decision rules were fixed before any run. Testing is frozen few-shot at 224 px, scored by
e3_label_swaps_dinov2.py. PanDerm's checkpoint (CC BY-NC-ND 4.0) is not in the repo. The check step also loads
PanDerm's own code from third_party/PanDerm, which is not in the repo either.
Steps (SLURM jobs in longleaf/7_stronger_networks/panderm/):
  check            PanDerm mapped onto timm's ViT-L/16 must give PanDerm's own CLS features (CPU)
  train --task i   PanDerm on PlantVillage (38 classes, 5,400 images), one seed (GPU; i in 0-5)
  features         PanDerm on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             correctness of every network here on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  summarize        -> pilot/out_s30/summary.txt (CPU)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402
import e7_combining_features as S24    # noqa: E402
import e3_label_swaps_dinov2 as S28    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s30"
SEEDS = S22.SEEDS
B = "vitl_panderm"
PANDERM_CODE = P.ROOT / "third_party" / "PanDerm" / "classification" / "models" / "modeling_finetune.py"
NETS = {B: ["imagenet", "plant"], "vitl_clip": ["imagenet", "plant"], "vitl_monet": ["imagenet", "plant"]}
NAMES = {(B, "imagenet"): "PanDerm", (B, "plant"): "PanDerm + PlantVillage",
         ("vitl_clip", "imagenet"): "CLIP ViT-L", ("vitl_clip", "plant"): "CLIP ViT-L + PlantVillage",
         ("vitl_monet", "imagenet"): "MONET", ("vitl_monet", "plant"): "MONET + PlantVillage",
         ("combo", "big"): "CLIP + MONET, both + PlantVillage"}
COMPS = [((B, "imagenet"), ("combo", "big")),               # F1
         ((B, "plant"), (B, "imagenet")),                   # F2
         ((B, "imagenet"), ("vitl_monet", "imagenet")),
         ((B, "imagenet"), ("vitl_clip", "plant")),
         ((B, "plant"), ("combo", "big"))]


def check():
    """Compare PanDerm's own model code (third_party/PanDerm) with our timm mapping, on 8 HAM10000 images."""
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("panderm_modeling", PANDERM_CODE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                   # timm's register_model looks the module up
    spec.loader.exec_module(mod)
    ref = mod.panderm_large_patch16_224(drop_path_rate=0.0).eval()
    sd = torch.load(S1.DATA / "panderm" / "panderm_ll_data6_checkpoint-499.pth", map_location="cpu",
                    weights_only=True)
    missing, unexpected = ref.load_state_dict({k[len("encoder."):]: v for k, v in sd.items()
                                               if k.startswith("encoder.")}, strict=False)
    print("PanDerm's own model: missing", missing, "unexpected", unexpected, flush=True)
    assert set(missing) <= S1.head_keys(B) and not unexpected
    ours = S1.imagenet_model(B).eval()
    _, images = S1.load_target("ham")
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in S1.norm_stats(B))
    x = (torch.from_numpy(np.array(images[:8])).float().div(255) - mean) / std
    with torch.no_grad():
        a = ref.forward_features(x, is_train=False)
        c = S1.stage_features(B, ours, x)["cls"]
    diff = float((a - c).abs().max() / a.abs().max())
    print(f"PanDerm on timm's ViT-L/16: largest relative difference from PanDerm's own code {diff:.2e}", flush=True)
    assert diff < 1e-4, "the timm mapping does not reproduce PanDerm"


def pair(t, ks):
    """The plant-trained CLIP ViT-L + MONET pair's correctness, from e7_combining_features.py."""
    Z = np.load(S24.OUT / f"combo_{t}.npz")
    return {("combo", f"big_s{s}"): {(sp, k): Z[f"big|{s}|{sp}|{k}"] for sp in S1.SPLITS for k in ks} for s in SEEDS}


def summarize():
    order, levels, gains, get = S28.score(NETS, NAMES, COMPS, OUT, extra=pair)
    f1, f2 = (bool(get(*c).lo > 0) for c in COMPS[:2])
    rules = pd.DataFrame([dict(rule="F1", test="PanDerm as it comes beats the plant-trained CLIP ViT-L + MONET pair",
                               holds=f1),
                          dict(rule="F2", test="PlantVillage training improves PanDerm", holds=f2)])
    reading = ("Plant training adds even to the strongest dermatology model; it is a practical add-on." if f1 and f2
               else "For practice, a dermatology foundation model is the better choice; plant training is a finding "
               "about transfer for general-purpose networks." if f1 else
               "Our plant-trained pair is not beaten by a dermatology foundation model, and plants help it too."
               if f2 else
               "Our plant-trained pair is not beaten by PanDerm, and PanDerm does not gain from plants.")
    learn = S28.learnability(B, [("plant", s) for s in SEEDS])
    extra = ["PanDerm on PlantVillage, final training accuracy: "
             + ", ".join(f"{v:.3f}" for v in learn.train_acc), ""]
    S28.report(OUT, "Leaves to Lesions -- a dermatology foundation model, PanDerm (frozen, 224 px; tests fixed in "
               "pilot/7_stronger_networks/plan_panderm.md before any run).", order, levels, gains, NAMES, COMPS, rules, reading, extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "train", "features", "evaluate", "skin", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    S22.NETS, S22.OUT = NETS, OUT
    old = {(b, c) for b in ("vitl_clip", "vitl_monet") for c in S22.conds(b)}
    if a.step == "train":
        S1.train(B, "plant", SEEDS[a.task])
    elif a.step == "features":
        S28.features(NETS, old)
    elif a.step == "evaluate":
        S28.evaluate(NETS, old)
    else:
        {"check": check, "skin": S22.skin, "summarize": summarize}[a.step]()
