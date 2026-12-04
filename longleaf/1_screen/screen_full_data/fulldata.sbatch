#!/bin/bash
#SBATCH --job-name=s3_fulldata
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.log

# Full-data ceiling: logistic regression on all training-pool labels for every non-control condition of one
# backbone x target (CLIP included); finished conditions are skipped.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/1_screen/e1_screen.py fulldata --task "$SLURM_ARRAY_TASK_ID"
