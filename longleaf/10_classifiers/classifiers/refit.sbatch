#!/bin/bash
#SBATCH --job-name=s40_refit
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.log

# LR, NCM, LDA, JS-NCM, JS-LDA and the cache term on one task (backbone x target; DINO ViT-S on HAM10000, with
# the ISIC 2018 test set, in four tasks). Finished conditions are skipped.

set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/10_classifiers/e10_classifiers.py refit --task "$SLURM_ARRAY_TASK_ID"
