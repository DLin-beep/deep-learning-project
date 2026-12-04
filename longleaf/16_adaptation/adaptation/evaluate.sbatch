#!/bin/bash
#SBATCH --job-name=s46_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/%x_%A_%a.log

# One network's linear probe on protocol C's tests, as in the paper: HAM10000, DDR, ISIC from the HAM10000 shots,
# HyperKvasir.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/16_adaptation/e16_adaptation.py evaluate --task "$SLURM_ARRAY_TASK_ID"
