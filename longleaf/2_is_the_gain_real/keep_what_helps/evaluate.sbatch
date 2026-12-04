#!/bin/bash
#SBATCH --job-name=s9_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# Fusion, blending and ensembles for one source (0 PlantVillage, 1 healthy-vs-diseased PlantVillage, 2 Food-101).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_keep_what_helps.py evaluate --task "$SLURM_ARRAY_TASK_ID"
