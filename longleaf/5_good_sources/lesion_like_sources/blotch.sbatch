#!/bin/bash
#SBATCH --job-name=s18_blotch
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00

#SBATCH --output=logs/%x_%j.log

# A blotched copy of every COIL-100 image, and contact sheets.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_lesion_like_sources.py blotch
