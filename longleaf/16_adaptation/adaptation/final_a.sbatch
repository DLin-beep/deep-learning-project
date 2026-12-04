#!/bin/bash
#SBATCH --job-name=s46_final_a
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.log

# One network x protocol A target x shot: the linear probe, LoRA and full fine-tuning as chosen, on all 600 episodes
# (tasks 0-55).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/16_adaptation/e16_adaptation.py final_a --task "$SLURM_ARRAY_TASK_ID"
