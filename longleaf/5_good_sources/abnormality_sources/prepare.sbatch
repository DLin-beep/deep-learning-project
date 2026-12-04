#!/bin/bash
#SBATCH --job-name=s11_prepare
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00

#SBATCH --output=logs/%x_%j.log

# Download VisA (1.9 GB) and FruitNet (3.3 GB); 256 px copies, index and contact sheets
# -> data/visa256, data/fruit256, pilot/out_s11.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_abnormality_sources.py prepare
