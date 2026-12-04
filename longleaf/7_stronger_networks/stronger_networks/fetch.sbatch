#!/bin/bash
#SBATCH --job-name=s22_fetch
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00

#SBATCH --output=logs/%x_%j.log

# Download the stronger networks' weights (DINOv2 ViT-B/L, OpenAI CLIP ViT-L/14, MONET) into the shared cache, and
# check the Hugging Face CLIP conversion against timm's OpenAI CLIP. Needs the network, so no HF_HUB_OFFLINE here.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface"
"$PY" -I archive/paper-v1/7_stronger_networks/e7_stronger_networks.py fetch
