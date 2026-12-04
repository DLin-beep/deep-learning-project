#!/bin/bash
#SBATCH --job-name=plantdiff_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.log

# Few-shot predictions on HAM10000; external predictions on the ISIC 2018 test set.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/7_stronger_networks/e7_plant_differences_at_higher_accuracy.py evaluate
