#!/bin/bash
#SBATCH --job-name=s9_blend_extract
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

# Features of the ImageNet/source weight blends (a = 0.25 / 0.5 / 0.75) on HAM10000 and the ISIC 2018 test set.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_keep_what_helps.py blend_extract
