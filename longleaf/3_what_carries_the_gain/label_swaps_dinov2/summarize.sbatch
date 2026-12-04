#!/bin/bash
#SBATCH --job-name=s28_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log

# Tables and the pre-registered verdict -> pilot/out_s28/summary.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/3_what_carries_the_gain/e3_label_swaps_dinov2.py summarize
