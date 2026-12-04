#!/bin/bash
#SBATCH --job-name=s47_lesion_intervals
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.log

# Each seed's gain in the final grid and in REAP option 1 -> pilot/out_s46/seeds.csv. Then the paper's ISIC 2018 test
# intervals by lesion, with the predictions in the paper's log that held on ISIC rechecked by lesion
# -> pilot/out_s47/intervals.csv, predictions.csv, classes.csv and summary.txt.
# CPU only, and nothing is refit.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/16_adaptation/e16_seeds.py
"$PY" -I pilot/17_lesion_intervals/e17_lesion_intervals.py
