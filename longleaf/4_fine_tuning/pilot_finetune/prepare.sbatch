#!/bin/bash
#SBATCH --job-name=l2l_prepare
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# CPU preparation: download HAM10000 if it is not there yet (ISIC 2018 Task 3 training set, CC BY-NC 4.0),
# build the uint8 evaluation-image cache, and check that the bootstrap reproduces the first pilot's intervals.

set -euo pipefail
source longleaf/env.sh

HAM="$ROOT/data/ham"
if [[ ! -f "$HAM/ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv" ]]; then
  mkdir -p "$HAM"
  cd "$HAM"
  B=https://isic-challenge-data.s3.amazonaws.com/2018
  curl -sSfL -o gt.zip "$B/ISIC2018_Task3_Training_GroundTruth.zip"
  curl -sSfL -o lesion_groupings.csv "$B/ISIC2018_Task3_Training_LesionGroupings.csv"
  curl -sSfL -o images.zip "$B/ISIC2018_Task3_Training_Input.zip"
  unzip -q -o gt.zip
  unzip -q -o images.zip
  rm images.zip gt.zip
  cd "$ROOT"
fi
n=$(ls "$HAM/ISIC2018_Task3_Training_Input" | grep -c '\.jpg$')
test "$n" -eq 10015 || { echo "expected 10015 HAM10000 images, found $n"; exit 1; }
# The same files as the first pilot's.
( cd "$HAM" && md5sum -c - <<'EOF'
4a40e7c2c1ce6a9d1e4711dbcbb8cb06  ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv
9517b6aa6902d6c27e234bac8279a64a  lesion_groupings.csv
EOF
)
echo "HAM10000 ready: $n images"

"$PY" -I archive/paper-v1/4_fine_tuning/e4_pilot_finetune.py cache
"$PY" -I archive/paper-v1/4_fine_tuning/e4_pilot_finetune.py bootcheck
