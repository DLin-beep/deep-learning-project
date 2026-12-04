#!/bin/bash
#SBATCH --job-name=s15_dd_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00

#SBATCH --output=logs/%x_%j.log

# Disease directions: few-shot tests on HAM10000 and ISIC -> pilot/out_s15/disease_dirs.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/3_what_carries_the_gain/e3_disease_directions.py evaluate
