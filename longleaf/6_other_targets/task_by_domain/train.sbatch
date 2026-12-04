#!/bin/bash
#SBATCH --job-name=s33_train
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.log

# DINO ViT-S on HAM10000 with diagnosis or body-site labels, one seed.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/6_other_targets/e6_task_by_domain.py train --task "$SLURM_ARRAY_TASK_ID"
