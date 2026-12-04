#!/bin/bash
#SBATCH --job-name=s46_train
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.log

# Seed s's network: synthetic pairs on COIL-100 views, pair loss, the paper's recipe; then the learnt check.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/16_adaptation/e16_adaptation.py train --task "$SLURM_ARRAY_TASK_ID"
