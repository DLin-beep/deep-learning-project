#!/bin/bash
#SBATCH --job-name=s11_crop_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log

# Few-shot predictions on HAM10000 and external predictions on ISIC for the cropped-FruitNet networks.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_fruit_crop.py evaluate
