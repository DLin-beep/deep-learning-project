#!/bin/bash
#SBATCH --job-name=s27_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.log

# Correctness of every network on one target (breast ultrasound, endoscopy, chest X-rays or retinal grading).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/6_other_targets/e6_other_organs_stronger_networks.py evaluate --target "$SLURM_ARRAY_TASK_ID"
