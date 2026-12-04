#!/bin/bash
#SBATCH --job-name=s46_gonogo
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

# The go/no-go check: one network (plain, ours seeds 0-5) x PAD-UFES-20 or CUB, full fine-tuning at plain's choice,
# on the check's own 600 5-shot episodes (tasks 0-13).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/16_adaptation/e16_adaptation.py gonogo --task "$SLURM_ARRAY_TASK_ID"
