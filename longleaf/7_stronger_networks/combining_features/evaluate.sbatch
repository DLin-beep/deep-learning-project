#!/bin/bash
#SBATCH --job-name=s24_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00

#SBATCH --output=logs/%x_%j.log

# Every combination of networks (mix, plant3 control, big) on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/7_stronger_networks/e7_combining_features.py evaluate
