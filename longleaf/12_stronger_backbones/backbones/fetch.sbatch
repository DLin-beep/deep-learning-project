#!/bin/bash
#SBATCH --job-name=s42_fetch
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# NOT PART OF THE CHAIN: downloads DINOv3 ViT-L/16's weights (DINOv3 License) from timm's mirror into the shared
# Hugging Face cache. Submit it only after accepting the DINOv3 License. submit.sh then includes DINOv3's tasks.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface"
E12_ALLOW_DOWNLOAD=1 "$PY" -I pilot/12_stronger_backbones/e12_stronger_backbones.py fetch
