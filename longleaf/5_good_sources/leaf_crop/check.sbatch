#!/bin/bash
#SBATCH --job-name=s20_check
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

#SBATCH --output=logs/%x_%j.log

# The cropped-leaf sampler: same images and labels as the uncropped leaves, crops present. Fails before any GPU time.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_leaf_crop.py check
