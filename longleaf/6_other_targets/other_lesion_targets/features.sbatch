#!/bin/bash
#SBATCH --job-name=s16_features
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# Generalization test: features of one backbone's networks (DINO ViT-S, DINOv2 ViT-S, DINO ViT-B) on the three targets.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/6_other_targets/e6_other_lesion_targets.py features --task "$SLURM_ARRAY_TASK_ID"
