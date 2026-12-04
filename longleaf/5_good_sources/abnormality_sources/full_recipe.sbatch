#!/bin/bash
#SBATCH --job-name=s11_full_recipe
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.log

# All-label ceiling: learning-rate search on split 0 (3 rates x 2 starts).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/4_fine_tuning/e4_full_finetune.py recipe --task "$SLURM_ARRAY_TASK_ID"
