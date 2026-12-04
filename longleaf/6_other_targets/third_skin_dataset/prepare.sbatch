#!/bin/bash
#SBATCH --job-name=s17_prepare
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

#SBATCH --output=logs/%x_%j.log

# Third skin dataset: download the HIBA dermoscopic images from the ISIC archive, index and 224 px cache.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/6_other_targets/e6_third_skin_dataset.py prepare
