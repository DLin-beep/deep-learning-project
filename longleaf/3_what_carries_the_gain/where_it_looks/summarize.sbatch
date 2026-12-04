#!/bin/bash
#SBATCH --job-name=s7_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Attention-on-lesion tables -> pilot/out_s7/summary.txt
set -euo pipefail
source longleaf/env.sh
"$PY" -I archive/paper-v1/3_what_carries_the_gain/e3_where_it_looks.py summarize
