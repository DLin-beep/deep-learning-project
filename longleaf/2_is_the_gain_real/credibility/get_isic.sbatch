#!/bin/bash
#SBATCH --job-name=s4_get_isic
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log

# ISIC 2018 (isic-challenge-data.s3.amazonaws.com, CC BY-NC): the Task 3 test set with its released labels (the
# held-out test set) and the Task 1-2 training images with the Task 2 dermoscopic-attribute masks (for probes).
set -euo pipefail
source longleaf/env.sh
D="$ROOT/data/isic2018"
mkdir -p "$D" && cd "$D"
[[ -f .done ]] && { cat .done; exit 0; }
B=https://isic-challenge-data.s3.amazonaws.com/2018
for f in ISIC2018_Task3_Test_GroundTruth ISIC2018_Task2_Training_GroundTruth_v3 ISIC2018_Task3_Test_Input ISIC2018_Task1-2_Training_Input; do
  if [[ ! -f "$f.unzipped" ]]; then
    for attempt in 1 2 3 4 5; do
      curl -sSL --retry 5 --retry-delay 10 --speed-time 120 --speed-limit 200000 -C - -o "$f.zip" "$B/$f.zip" && break
      echo "retry $f ($attempt)"; sleep 15
    done
    unzip -q -o "$f.zip" && rm "$f.zip" && touch "$f.unzipped"
  fi
done
n_test=$(ls ISIC2018_Task3_Test_Input | grep -c '\.jpg$')
n_attr=$(ls ISIC2018_Task1-2_Training_Input | grep -c '\.jpg$')
n_mask=$(ls ISIC2018_Task2_Training_GroundTruth_v3 | grep -c '\.png$')
test "$n_test" -eq 1512 && test "$n_attr" -eq 2594 && test "$n_mask" -eq $((5 * 2594))
ls ISIC2018_Task3_Test_GroundTruth
echo "task3 test: $n_test images; task1-2 training: $n_attr images; task2 masks: $n_mask" > .done
cat .done
