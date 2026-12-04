#!/bin/bash
#SBATCH --job-name=s19_leaf
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

#SBATCH --output=logs/%x_%j.log

# Download, extract and index the Chouhan et al. leaf database; 256 px letterboxed copies; the fixed held-out set.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_second_leaf_dataset.py leaf
