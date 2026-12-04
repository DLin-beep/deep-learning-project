#!/bin/bash
#SBATCH --job-name=s46_reap_summary
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# REAP option 1's table -> pilot/out_s46/reap/reap.csv.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/16_adaptation/e16_reap.py summary
