#!/bin/bash
#SBATCH --job-name=l2l_ft_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Tables and bootstrap intervals -> pilot/out_ft/summary.txt

set -euo pipefail
source longleaf/env.sh
"$PY" -I archive/paper-v1/4_fine_tuning/e4_pilot_finetune.py summarize
