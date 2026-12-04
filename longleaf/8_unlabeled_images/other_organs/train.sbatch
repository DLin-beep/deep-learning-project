#!/bin/bash
#SBATCH --job-name=s36_train
#SBATCH --partition=l40-gpu,a100-gpu,volta-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-47
#SBATCH --output=logs/%x_%A_%a.log

# DINO ViT-S on one organ's pool for 4,200 steps, with or without synthetic defects, one seed.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_other_organs.py train --task "$SLURM_ARRAY_TASK_ID"
