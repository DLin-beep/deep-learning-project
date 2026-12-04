#!/bin/bash
#SBATCH --job-name=s42_train
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-23
#SBATCH --output=logs/%x_%A_%a.log

# One backbone x seed trained on PlantVillage healthy vs diseased: the paper's recipe at the backbone's resolution.
# Tasks 0-5 DINOv2 ViT-L (518 px), 6-11 DINOv2 ViT-B (518 px), 12-17 DINOv3 ViT-L (512 px), 18-23 CLIP ViT-L (224 px).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/12_stronger_backbones/e12_stronger_backbones.py train --task "$SLURM_ARRAY_TASK_ID"
