#!/bin/bash
#SBATCH --job-name=s11_crop
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# FruitNet cropped to the fruit from the saved attention maps (e5_fruit_crop.py attention) -> data/fruit256crop, sheets.
set -euo pipefail
source longleaf/env.sh
"$PY" -I archive/paper-v1/5_good_sources/e5_fruit_crop.py crop
