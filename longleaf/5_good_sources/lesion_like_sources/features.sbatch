#!/bin/bash
#SBATCH --job-name=s18_features
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00

#SBATCH --output=logs/%x_%j.log

# New networks on HAM10000 and the ISIC 2018 test set; new and reference networks on PAD-UFES-20 and HIBA.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/5_good_sources/e5_lesion_like_sources.py features
