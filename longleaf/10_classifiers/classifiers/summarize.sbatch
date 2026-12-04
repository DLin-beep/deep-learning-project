#!/bin/bash
#SBATCH --job-name=s40_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log

# Tables 1 and 3 under each classifier, the default head, the episodes and the predictions
# -> pilot/out_s40/summary.txt. A rerun names a new subfolder, e.g. sbatch summarize.sbatch lesion_level
# -> pilot/out_s40/lesion_level/summary.txt.

set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/10_classifiers/e10_classifiers.py summarize ${1:+--into "$1"}
