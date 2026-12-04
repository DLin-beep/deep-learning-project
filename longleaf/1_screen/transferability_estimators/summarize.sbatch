#!/bin/bash
#SBATCH --job-name=est_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# The pre-registered tests and the summary, pilot/out_s38/summary.txt.
set -euo pipefail
source longleaf/env.sh
"$PY" -I archive/paper-v1/1_screen/e1_transferability_estimators.py summarize
