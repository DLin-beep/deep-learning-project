#!/bin/bash
#SBATCH --job-name=s40_atim
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.log

# alpha-TIM (transductive) on one task, at the readout LR chose on validation.

set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/10_classifiers/e10_classifiers.py atim --task "$SLURM_ARRAY_TASK_ID"
