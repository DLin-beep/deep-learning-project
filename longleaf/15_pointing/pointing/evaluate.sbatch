#!/bin/bash
#SBATCH --job-name=s45_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-36
#SBATCH --output=logs/%x_%A_%a.log

# One network, the paper's few-shot protocol on the five targets (HAM10000 also predicts the ISIC 2018 test set).
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/15_pointing/e15_pointing.py evaluate --task "$SLURM_ARRAY_TASK_ID"
