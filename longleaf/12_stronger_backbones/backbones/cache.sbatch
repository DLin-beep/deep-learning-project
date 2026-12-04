#!/bin/bash
#SBATCH --job-name=s42_cache
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.log

# One test's images at 518 or 512 px, from the original images in the pipeline's index (pilot/out_s42/cache).
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/12_stronger_backbones/e12_stronger_backbones.py cache --task "$SLURM_ARRAY_TASK_ID"
