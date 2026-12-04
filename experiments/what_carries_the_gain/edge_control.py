"""Tile-edge control for the tile-shuffle ablation of PlantVillage (plant_shuf), on DINO ViT-S only.

plant_grid has 4x4 tile borders with the tiles in place, and plant_gridshuf the same borders with the tiles permuted.
Each is trained with 6 seeds and the screen's recipe. The script then extracts HAM10000, ISIC 2018 test and
attribute-image features and makes the HAM10000 few-shot predictions. The ISIC test (credibility_checks.py), attention
(where_it_looks.py) and lesion-crop (lesion_crop.py) steps pick these conditions up like any other.

Usage (from the project root):
  python -I experiments/what_carries_the_gain/edge_control.py train --task i   (i in 0-11)
  python -I experiments/what_carries_the_gain/edge_control.py features | evaluate
"""
import argparse
import itertools
import sys
from pathlib import Path

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import source_screen as S1  # noqa: E402
import credibility_checks as S4  # noqa: E402

B = "vits_dino"
RUNS = list(itertools.product(S1.EDGE_CONTROLS, S1.SEEDS + S4.EXTRA_SEEDS))
CONDS = [f"{s}_s{t}" for s, t in RUNS]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "features", "evaluate"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "features":
        for t in ["ham", "isic_test", "isic_attr"]:
            S4.extract_conditions(B, t, CONDS)
    else:
        S4.evaluate_conditions(B, "ham", CONDS)
