#!/bin/bash
#SBATCH --job-name=s36_prepare
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Each organ's pool of unlabeled images, cached at 256 px, with a sheet of clean and defective examples.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_other_organs.py prepare
