#!/bin/bash
#SBATCH --job-name=s8_crops
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Lesion-cropped HAM10000 cache (HAM10000 lesion segmentations in data/ham10000_seg).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/3_what_carries_the_gain/e3_lesion_crop.py crops
