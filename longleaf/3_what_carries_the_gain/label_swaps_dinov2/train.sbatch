#!/bin/bash
#SBATCH --job-name=s28_train
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-17
#SBATCH --output=logs/%x_%A_%a.log

# DINOv2 ViT-B on PlantVillage species-only, healthy vs diseased, or Food-101, one seed (the screen's recipe).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/3_what_carries_the_gain/e3_label_swaps_dinov2.py train --task "$SLURM_ARRAY_TASK_ID"
