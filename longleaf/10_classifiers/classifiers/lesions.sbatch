#!/bin/bash
#SBATCH --job-name=s40_lesions
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# NOT PART OF THE CHAIN: downloads ISIC Archive metadata (lesion IDs of the ISIC 2018 test and training images,
# no images), so it is submitted by hand. A summary rerun then resamples ISIC lesions instead of images:
# sbatch --dependency=afterok:<this job> summarize.sbatch lesion_level

set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
E10_ALLOW_DOWNLOAD=1 "$PY" -I pilot/10_classifiers/e10_classifiers.py lesions
