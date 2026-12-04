"""Object-centric and label controls for the PlantVillage gain, on DINO ViT-S unless ADHOC_BACKBONE says otherwise.

Segmented PlantVillage shows one isolated object on a black background, and so does COIL-100 (100 everyday objects
x 72 views, no plants). If COIL-100 training gives the same gain, the effect is about isolated-object layout, not
plants. The two label controls train on the same PlantVillage images with other labels.

Sources and their train tasks:
  coil            COIL-100 (tasks 0-5)
  plant_species   PlantVillage with species labels only (14 classes), so nothing about the disease patches has to
                  be learnt (tasks 6-11)
  plant_disease2  PlantVillage with healthy-vs-diseased labels (2 classes; tasks 12-17)

Each source is trained with 6 seeds and the screen's recipe (5,400 images, 54 views per COIL-100 object). The script
then extracts HAM10000, ISIC 2018 test and attribute-image features and makes the HAM10000 few-shot predictions. The
ISIC test (credibility_checks.py), attention (where_it_looks.py) and lesion-crop (lesion_crop.py) steps pick the
conditions up like any other.

Environment:
  ADHOC_BACKBONE=vits_dinov2   runs the three controls for DINOv2 ViT-S (seeds 0-2, tasks 0-8)
  ADHOC_SOURCES, ADHOC_SEEDS   comma-separated overrides of the sources and seeds (e.g. seeds 3-5 for DINOv2)
  ADHOC_TARGETS                the screen's targets that features and predictions are made for (default ham,
                               e.g. cxr,ddr)

Usage (from the project root):
  python -I experiments/what_carries_the_gain/object_control.py train --task i   (i in 0-17)
  python -I experiments/what_carries_the_gain/object_control.py features | evaluate | external
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import source_screen as S1  # noqa: E402
import credibility_checks as S4  # noqa: E402

B = os.environ.get("ADHOC_BACKBONE", "vits_dino")
SEEDS = S1.SEEDS + (S4.EXTRA_SEEDS if B == S4.EXTRA_BACKBONE else [])
SEEDS = [int(t) for t in os.environ["ADHOC_SEEDS"].split(",")] if "ADHOC_SEEDS" in os.environ else SEEDS
SOURCES = os.environ["ADHOC_SOURCES"].split(",") if "ADHOC_SOURCES" in os.environ else S1.OBJECT_CONTROLS + S1.LABEL_CONTROLS
RUNS = list(itertools.product(SOURCES, SEEDS))
TARGETS = os.environ.get("ADHOC_TARGETS", "ham").split(",")
CONDS = [f"{s}_s{t}" for s, t in RUNS]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "features", "evaluate", "external"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "features":
        for t in TARGETS + (["isic_test", "isic_attr"] if "ham" in TARGETS else []):
            S4.extract_conditions(B, t, CONDS)
    elif a.step == "evaluate":
        for t in TARGETS:
            S4.evaluate_conditions(B, t, ["imagenet"] + CONDS)
    else:
        S4.external(B, ["imagenet"] + CONDS)
