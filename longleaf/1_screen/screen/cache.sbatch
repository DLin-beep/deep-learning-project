#!/bin/bash
#SBATCH --job-name=s1_cache
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# uint8 evaluation images + index for ham, ddr, cxr (ham reuses the fine-tuning cache).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/1_screen/e1_screen.py cache --task "$SLURM_ARRAY_TASK_ID"
