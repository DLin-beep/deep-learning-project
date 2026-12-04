#!/bin/bash
#SBATCH --job-name=s46_get_cropdisease
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log

# BSCD-FSL's CropDisease (Kaggle saroz014/plant-disease) into data/cropdisease with your Kaggle token
# (~/.kaggle/access_token, or a legacy ~/.kaggle/kaggle.json), then the check against BSCD-FSL's definition (38 classes,
# 43,456 images in dataset/train). The Kaggle client goes into its own environment, so the project's stays unchanged.
set -euo pipefail
source longleaf/env.sh
test -f ~/.kaggle/access_token || test -f ~/.kaggle/kaggle.json || { echo "no Kaggle token in ~/.kaggle"; exit 1; }
KV="$ROOT/.cache/kaggle_env"
[[ -x "$KV/bin/kaggle" ]] || { "$PY" -m venv "$KV" && "$KV/bin/pip" install --quiet kaggle; }
"$KV/bin/kaggle" --version
D="$ROOT/data/cropdisease"; mkdir -p "$D"
if [[ ! -f "$D/.done" ]]; then
  "$KV/bin/kaggle" datasets download -d saroz014/plant-disease -p "$D" --unzip
  du -sh "$D"
  touch "$D/.done"
fi
"$PY" -I pilot/16_adaptation/e16_adaptation.py crop_check
