#!/bin/bash
#SBATCH --job-name=s12_check
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

#SBATCH --output=logs/%x_%j.log

# Every sampler of the why-sources-transfer test: sizes, labels, the same images across label sets, held-out sets.
# Fails before any GPU time.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_why_sources_transfer.py check
