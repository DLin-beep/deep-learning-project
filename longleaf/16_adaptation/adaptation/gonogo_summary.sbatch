#!/bin/bash
#SBATCH --job-name=s46_gonogo_summary
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# The go/no-go check's results and the measured job times -> pilot/out_s46/gonogo.csv and gonogo.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/16_adaptation/e16_adaptation.py gonogo_summary
