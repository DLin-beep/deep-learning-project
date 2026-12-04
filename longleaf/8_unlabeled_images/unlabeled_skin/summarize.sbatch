#!/bin/bash
#SBATCH --job-name=s26_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00

#SBATCH --output=logs/%x_%j.log

# Levels, paired differences and the pre-registered predictions -> pilot/out_s26/summary.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_unlabeled_skin.py summarize
