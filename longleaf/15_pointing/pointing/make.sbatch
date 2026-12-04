#!/bin/bash
#SBATCH --job-name=s45_make
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.log

# Seed i's synthetic lesions and masks, for the leaves + COIL-100 pairs and the third test's COIL-100 pairs. Task 0
# also makes the lesions of the probe set and the learnt check, and VisA's defect masks, cropped like its photos.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/15_pointing/e15_pointing.py make --task "$SLURM_ARRAY_TASK_ID"
