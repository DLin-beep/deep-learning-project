#!/bin/bash
#SBATCH --job-name=s5_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.log

# HAM10000 few-shot predictions under other classifiers (logistic regression C = 0.01 / 1, nearest class mean),
# one backbone per task; finished conditions are skipped.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_robustness.py evaluate --task "$SLURM_ARRAY_TASK_ID"
