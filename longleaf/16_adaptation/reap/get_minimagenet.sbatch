#!/bin/bash
#SBATCH --job-name=s46_get_minimagenet
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log

# miniImageNet for REAP's source stage: Ravi and Larochelle's training split (twitter/meta-learning-lstm), and its 64
# classes' ILSVRC 2012 training images from Kaggle's ImageNet Object Localization Challenge. Accept the challenge's
# rules on kaggle.com first, and put your Kaggle token in ~/.kaggle. Only the 64 classes are kept, then the archive is
# deleted and the file lists are written. The Kaggle client goes into its own environment, so the project's stays
# unchanged.
set -euo pipefail
source longleaf/env.sh
KV="$ROOT/.cache/kaggle_env"
[[ -x "$KV/bin/kaggle" ]] || { "$PY" -m venv "$KV" && "$KV/bin/pip" install --quiet kaggle; }
D="$ROOT/data/imagenet"; mkdir -p "$D"
curl -sfL https://raw.githubusercontent.com/twitter/meta-learning-lstm/master/data/miniImagenet/train.csv \
  -o "$D/miniimagenet_train.csv"
test "$(tail -n +2 "$D/miniimagenet_train.csv" | wc -l)" -eq 38400
if [[ ! -f "$D/.done" ]]; then
  "$KV/bin/kaggle" competitions download -c imagenet-object-localization-challenge -p "$D"
  tail -n +2 "$D/miniimagenet_train.csv" | cut -d, -f2 | sort -u | sed 's|.*|ILSVRC/Data/CLS-LOC/train/&/*|' > "$D/classes.txt"
  test "$(wc -l < "$D/classes.txt")" -eq 64
  unzip -q "$D/imagenet-object-localization-challenge.zip" $(cat "$D/classes.txt") -d "$D"
  rm "$D/imagenet-object-localization-challenge.zip"
  du -sh "$D"
  touch "$D/.done"
fi
"$PY" -I pilot/16_adaptation/e16_reap.py data
