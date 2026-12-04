#!/bin/bash
#SBATCH --job-name=s42_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# Tables, the decision and the predictions -> pilot/out_s42/summary.txt.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/12_stronger_backbones/e12_stronger_backbones.py summarize
