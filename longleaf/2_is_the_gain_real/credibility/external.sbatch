#!/bin/bash
#SBATCH --job-name=s4_external
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.log

# HAM10000-trained few-shot classifiers -> ISIC 2018 Task 3 test set, one backbone per task.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_credibility.py external --task "$SLURM_ARRAY_TASK_ID"
