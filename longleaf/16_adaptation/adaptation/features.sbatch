#!/bin/bash
#SBATCH --job-name=s46_features
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/%x_%A_%a.log

# One network's features on protocol C's tests (existing files kept): 0 plain, 1-6 ours.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/16_adaptation/e16_adaptation.py features --task "$SLURM_ARRAY_TASK_ID"
