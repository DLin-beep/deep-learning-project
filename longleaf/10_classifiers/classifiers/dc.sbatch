#!/bin/bash
#SBATCH --job-name=s40_dc
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.log

# Distribution calibration on one task. Finished conditions are skipped.

set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/10_classifiers/e10_classifiers.py dc --task "$SLURM_ARRAY_TASK_ID"
