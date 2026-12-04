#!/bin/bash
#SBATCH --job-name=plantdiff_skin
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log

# Correctness of every PanDerm network on PAD-UFES-20 and HIBA (k = 5 / 20).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/7_stronger_networks/e7_plant_differences_at_higher_accuracy.py skin
