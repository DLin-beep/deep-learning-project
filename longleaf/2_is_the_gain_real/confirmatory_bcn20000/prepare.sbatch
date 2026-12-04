#!/bin/bash
#SBATCH --job-name=s31_prepare
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.log

# BCN20000 from the ISIC Archive: 8 classes, at most 1,500 images a class by lesion, cached at 224 px (needs internet).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_confirmatory_bcn20000.py prepare
