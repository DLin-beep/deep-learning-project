#!/bin/bash
#SBATCH --job-name=s14_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00

#SBATCH --output=logs/%x_%j.log

# Probes, tests and the pre-registered verdict -> pilot/out_s14/summary.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_size_features.py summarize
