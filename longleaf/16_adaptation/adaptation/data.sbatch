#!/bin/bash
#SBATCH --job-name=s46_data
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.log

# One dataset's table, fixed episodes and 257-px images: 0 ISIC, 1 ChestX, 2 EuroSAT, 3 CropDisease, 4 CUB, 5 Places,
# 6 PAD-UFES-20 (development only). CUB and PAD-UFES-20 also get the go/no-go check's own episodes.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/16_adaptation/e16_adaptation.py data --task "$SLURM_ARRAY_TASK_ID"
