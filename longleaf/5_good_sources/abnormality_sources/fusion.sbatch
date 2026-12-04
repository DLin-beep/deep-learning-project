#!/bin/bash
#SBATCH --job-name=s11_fusion
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.log

# Fusion and ensemble with ImageNet, as in keep what helps (stage 9), for one abnormality source (0 VisA, 1 FruitNet).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_abnormality_sources.py fusion --task "$SLURM_ARRAY_TASK_ID"
