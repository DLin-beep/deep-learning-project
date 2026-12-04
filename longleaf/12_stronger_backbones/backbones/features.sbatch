#!/bin/bash
#SBATCH --job-name=s42_features
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/%x_%A_%a.log

# One backbone x test, every condition (as released and the six plant seeds), at the backbone's resolution. Tasks in
# blocks of six tests: DINOv2 ViT-L, DINOv3 ViT-L, CLIP ViT-L, DINOv2 ViT-B, PanDerm. Existing features are kept.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/12_stronger_backbones/e12_stronger_backbones.py features --task "$SLURM_ARRAY_TASK_ID"
