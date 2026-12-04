#!/bin/bash
#SBATCH --job-name=s46_reap_test
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.log

# REAP's frozen prototype test of one network's last epoch (tasks 0-6) on ISIC, ChestX, EuroSAT and CropDisease:
# 4,000 episodes per target and shot, the same for every network.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/16_adaptation/e16_reap.py test --task "$SLURM_ARRAY_TASK_ID"
