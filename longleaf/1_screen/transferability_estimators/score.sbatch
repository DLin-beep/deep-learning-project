#!/bin/bash
#SBATCH --job-name=est_score
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# LogME, H-score and GBC for every network of the screen on each target's never-test images.
set -euo pipefail
source longleaf/env.sh
"$PY" -I archive/paper-v1/1_screen/e1_transferability_estimators.py score
