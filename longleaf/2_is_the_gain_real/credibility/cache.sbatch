#!/bin/bash
#SBATCH --job-name=s4_cache
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.log

# uint8 224 px crops + index for the ISIC 2018 Task 3 test set (0) and the Task 1-2 attribute images (1).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_credibility.py cache --task "$SLURM_ARRAY_TASK_ID"
