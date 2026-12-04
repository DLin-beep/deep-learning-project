#!/bin/bash
#SBATCH --job-name=s36_features
#SBATCH --partition=l40-gpu,a100-gpu,volta-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.log

# The new networks and the unlabeled-skin networks on one organ's target.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_other_organs.py features --task "$SLURM_ARRAY_TASK_ID"
