#!/bin/bash
#SBATCH --job-name=s4_extract
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.log

# Features of every condition on the two ISIC sets (and of the extra seeds on HAM10000), one backbone per task.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_credibility.py extract --task "$SLURM_ARRAY_TASK_ID"
