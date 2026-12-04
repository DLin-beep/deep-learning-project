#!/bin/bash
#SBATCH --job-name=s5_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log

# Classifier robustness, representation drift and multiple-comparison tables -> pilot/out_s5/summary.txt
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_robustness.py summarize
