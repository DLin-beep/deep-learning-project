#!/bin/bash
#SBATCH --job-name=s7_masks
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# ISIC 2018 Task 1 lesion masks for the 2,594 Task 1-2 training images -> 14 x 14 patch fractions.
set -euo pipefail
source longleaf/env.sh
D="$ROOT/data/isic2018"
f=ISIC2018_Task1_Training_GroundTruth
if [[ ! -f "$D/$f.unzipped" ]]; then
  curl -sSL --retry 5 --retry-delay 10 -o "$D/$f.zip" "https://isic-challenge-data.s3.amazonaws.com/2018/$f.zip"
  (cd "$D" && unzip -q -o "$f.zip" && rm "$f.zip" && touch "$f.unzipped")
fi
test "$(ls "$D/$f" | grep -c '_segmentation\.png$')" -eq 2594
"$PY" -I archive/paper-v1/3_what_carries_the_gain/e3_where_it_looks.py masks
