#!/bin/bash
#SBATCH --job-name=s26_combos
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00

#SBATCH --output=logs/%x_%j.log

# The side-by-side combinations (ImageNet + plants, + lighter plants, + Food-101) on every test.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_unlabeled_skin.py combos
