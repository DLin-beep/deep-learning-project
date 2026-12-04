#!/bin/bash
#SBATCH --job-name=s46_make
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.log

# Seed s's synthetic lesions on 2,700 COIL-100 views (lesion generator v1).
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/16_adaptation/e16_adaptation.py make --task "$SLURM_ARRAY_TASK_ID"
