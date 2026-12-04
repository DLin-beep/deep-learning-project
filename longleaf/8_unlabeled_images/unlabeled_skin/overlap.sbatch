#!/bin/bash
#SBATCH --job-name=s26_overlap
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00

#SBATCH --output=logs/%x_%j.log

# The ISIC 2018 test images most similar to a HAM10000 image, with a contact sheet of the top 24 pairs.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_unlabeled_skin.py overlap
