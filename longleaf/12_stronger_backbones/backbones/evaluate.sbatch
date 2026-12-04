#!/bin/bash
#SBATCH --job-name=s42_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/%x_%A_%a.log

# One backbone x target, the paper's few-shot protocol (HAM10000 also predicts the ISIC 2018 test set). Tasks in blocks
# of five targets: DINOv2 ViT-L, DINOv3 ViT-L, CLIP ViT-L, DINOv2 ViT-B, PanDerm, DINO ViT-S. Existing ones are kept.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/12_stronger_backbones/e12_stronger_backbones.py evaluate --task "$SLURM_ARRAY_TASK_ID"
