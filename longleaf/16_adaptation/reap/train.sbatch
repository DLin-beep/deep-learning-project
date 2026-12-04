#!/bin/bash
#SBATCH --job-name=s46_reap_train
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

# REAP's source stage from one network (tasks 0-6: plain, ours seeds 0-5). REAP's train() runs as its README sets it
# up, on miniImageNet's 64 classes, without its per-epoch target tests. A rerun resumes from the last epoch.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/16_adaptation/e16_reap.py train --task "$SLURM_ARRAY_TASK_ID"
