#!/bin/bash
#SBATCH --job-name=s15_ft_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00

#SBATCH --output=logs/%x_%j.log

# Fine-tuning curve table -> pilot/out_s15/ft_curve.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/4_fine_tuning/e4_finetune_curve.py summarize
