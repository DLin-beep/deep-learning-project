#!/bin/bash
#SBATCH --job-name=s16_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00

#SBATCH --output=logs/%x_%j.log

# Generalization test: few-shot tests, gains and predictions -> pilot/out_s16/summary.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/6_other_targets/e6_other_lesion_targets.py evaluate
