#!/bin/bash
#SBATCH --job-name=s46_dev_a
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.log

# Plain x development domain x shot x method: every configuration of the method's grid, on the domain's 100 episodes
# (tasks 0-11: CUB, Places, PAD-UFES-20 x 1, 5 shots x full fine-tuning, LoRA).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/16_adaptation/e16_adaptation.py dev_a --task "$SLURM_ARRAY_TASK_ID"
