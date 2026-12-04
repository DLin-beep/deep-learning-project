#!/bin/bash
#SBATCH --job-name=s1_extract
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.log

# Features for one backbone x target (array index), for each condition whose source was trained on that backbone;
# finished conditions are skipped.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/1_screen/e1_screen.py extract --task "$SLURM_ARRAY_TASK_ID"
