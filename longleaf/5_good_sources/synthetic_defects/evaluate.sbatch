#!/bin/bash
#SBATCH --job-name=s34_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/%x_%A_%a.log

# 0: few-shot on HAM10000 and external ISIC; 1-6: correctness on one other test set.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_synthetic_defects.py evaluate --task "$SLURM_ARRAY_TASK_ID"
