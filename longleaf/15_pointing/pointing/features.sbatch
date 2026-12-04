#!/bin/bash
#SBATCH --job-name=s45_features
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-36
#SBATCH --output=logs/%x_%A_%a.log

# One network: features on the six tests (existing files kept), the Task 1 patch tokens and the probe set. Tasks 0-6
# are the baselines (ImageNet only and plant_disease2_s0-5), 7-36 the first two tests, 37-48 the third.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/15_pointing/e15_pointing.py features --task "$SLURM_ARRAY_TASK_ID"
