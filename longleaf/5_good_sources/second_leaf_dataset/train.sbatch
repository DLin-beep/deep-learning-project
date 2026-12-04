#!/bin/bash
#SBATCH --job-name=s19_train
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.log

# One source x seed from the second leaf dataset (leaf_disease, leaf_species x 6 seeds), the screen's recipe.
# Logs the held-out source accuracy.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/5_good_sources/e5_second_leaf_dataset.py train --task "$SLURM_ARRAY_TASK_ID"
