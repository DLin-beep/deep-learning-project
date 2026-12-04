#!/bin/bash
#SBATCH --job-name=s17_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00

#SBATCH --output=logs/%x_%j.log

# Third skin dataset: few-shot tests and predictions -> pilot/out_s16/third_skin.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/6_other_targets/e6_third_skin_dataset.py evaluate
