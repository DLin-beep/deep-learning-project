#!/bin/bash
#SBATCH --job-name=est_quick
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# Smoke test: DINO ViT-S on HAM10000 with one seed, into pilot/out_s38/quick.
set -euo pipefail
source longleaf/env.sh
EST_QUICK=1 "$PY" -I archive/paper-v1/1_screen/e1_transferability_estimators.py score
