#!/bin/bash
#SBATCH --job-name=s2_recipe
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.log

# Learning-rate search on split 0's validation set, one backbone x target per task (resumable).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/4_fine_tuning/e4_finetune_all.py recipe --task "$SLURM_ARRAY_TASK_ID"
