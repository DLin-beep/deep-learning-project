#!/bin/bash
#SBATCH --job-name=plantdiff_recipe
#SBATCH --partition=volta-gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.log

# Fine-tuning learning rate on split 0's validation set, one network per task (0 DINOv2 ViT-B, 1 PanDerm; resumable).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/7_stronger_networks/e7_plant_differences_at_higher_accuracy.py recipe --task "$SLURM_ARRAY_TASK_ID"
