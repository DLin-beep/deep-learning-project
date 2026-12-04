#!/bin/bash
#SBATCH --job-name=s15_ft_run
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-39
#SBATCH --output=logs/%x_%A_%a.log

# Fine-tuning curve: one budget (20 or 100 per class) x start (ImageNet or PlantVillage seed 0-2) x split.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/4_fine_tuning/e4_finetune_curve.py run --task "$SLURM_ARRAY_TASK_ID"
