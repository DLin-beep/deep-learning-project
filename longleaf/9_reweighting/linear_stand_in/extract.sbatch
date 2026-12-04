#!/bin/bash
#SBATCH --job-name=s37_extract
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# Plant and Food-101 images under the networks the maps need.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/9_reweighting/e9_linear_stand_in.py extract --task "$SLURM_ARRAY_TASK_ID"
