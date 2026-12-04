#!/bin/bash
#SBATCH --job-name=s18_fish
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

#SBATCH --output=logs/%x_%j.log

# Download, extract and index MatsyaDx-BD (skin disease and healthy); 256 px letterboxed copies; held-out fish.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_lesion_like_sources.py fish
