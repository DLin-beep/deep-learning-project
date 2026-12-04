#!/bin/bash
#SBATCH --job-name=s11_crop_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# Tables -> pilot/out_s11/fruit_crop.txt, then the abnormality sources' summary again, so it includes them.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/5_good_sources/e5_fruit_crop.py summarize && "$PY" -I archive/paper-v1/5_good_sources/e5_abnormality_sources.py summarize
