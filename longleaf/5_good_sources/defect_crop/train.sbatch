#!/bin/bash
#SBATCH --job-name=s21_train
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.log

# One seed of the cropped VisA network (visa_defect_crop x 6 seeds), the screen's recipe.
# Logs the held-out source accuracy.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/5_good_sources/e5_defect_crop.py train --task "$SLURM_ARRAY_TASK_ID"
