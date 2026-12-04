#!/bin/bash
#SBATCH --job-name=s2_cache256
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# 256x256 uint8 training-crop cache per target.
set -euo pipefail
source longleaf/env.sh
"$PY" -I archive/paper-v1/4_fine_tuning/e4_finetune_all.py cache256 --task "$SLURM_ARRAY_TASK_ID"
