#!/bin/bash
#SBATCH --job-name=s29_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log

# Few-shot predictions on HAM10000; external predictions on the ISIC 2018 test set.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_longer_self_supervision.py evaluate
