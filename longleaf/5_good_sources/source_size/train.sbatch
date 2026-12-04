#!/bin/bash
#SBATCH --job-name=s13_train
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-65
#SBATCH --output=logs/%x_%A_%a.log

# One source-size variant x seed (11 PlantVillage sizes and step budgets x 6 seeds, longest first).
# Logs the held-out source accuracy.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/5_good_sources/e5_source_size.py train --task "$SLURM_ARRAY_TASK_ID"
