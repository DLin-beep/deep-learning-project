#!/bin/bash
#SBATCH --job-name=s45_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# Tables, diagnostics, gates and predictions -> pilot/out_s45/summary.txt.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/15_pointing/e15_pointing.py summarize
