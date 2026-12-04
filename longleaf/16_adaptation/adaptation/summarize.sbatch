#!/bin/bash
#SBATCH --job-name=s46_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# The final grid's tables, the comparison with docs/leaderboard.md, the primary comparison and the headline
# -> pilot/out_s46/protocol_a.csv, leaderboard.csv, verdict.json and summary.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/16_adaptation/e16_adaptation.py summarize
