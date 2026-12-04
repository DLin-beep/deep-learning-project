#!/bin/bash
#SBATCH --job-name=s4_leace
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log

# LEACE: erase the attribute directions (vs random directions) and rerun the HAM10000 few-shot evaluation.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_credibility.py leace
