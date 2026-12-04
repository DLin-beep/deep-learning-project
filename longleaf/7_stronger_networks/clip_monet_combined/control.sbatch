#!/bin/bash
#SBATCH --job-name=s25_control
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00

#SBATCH --output=logs/%x_%j.log

# Control: CLIP ViT-L + MONET combined as they come (no training), then the comparison -> pilot/out_s25/summary.txt.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/7_stronger_networks/e7_clip_monet_combined.py evaluate
"$PY" -I archive/paper-v1/7_stronger_networks/e7_clip_monet_combined.py summarize
