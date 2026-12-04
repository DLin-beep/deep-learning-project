#!/bin/bash
#SBATCH --job-name=s40_base_cache
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# The 13,000 base images of distribution calibration (screen sources, images no compared run trained on where
# possible), cached at 224 px.

set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/10_classifiers/e10_classifiers.py base_cache
