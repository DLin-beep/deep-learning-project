#!/bin/bash
#SBATCH --job-name=s31_probe
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# PanDerm as it comes: full-data linear probes on HAM10000.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_confirmatory_bcn20000.py probe
