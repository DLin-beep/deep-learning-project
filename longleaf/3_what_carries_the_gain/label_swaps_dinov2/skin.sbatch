#!/bin/bash
#SBATCH --job-name=s28_skin
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log

# Correctness of every network in this test on PAD-UFES-20 and HIBA (k = 5 / 20).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/3_what_carries_the_gain/e3_label_swaps_dinov2.py skin
