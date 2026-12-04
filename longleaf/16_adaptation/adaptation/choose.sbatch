#!/bin/bash
#SBATCH --job-name=s46_choose
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# Plain's development choices -> pilot/out_s46/dev.json and dev_choices.csv. The go/no-go jobs read dev.json and
# record its hash.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/16_adaptation/e16_adaptation.py choose
