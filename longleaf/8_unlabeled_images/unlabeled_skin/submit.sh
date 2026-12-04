#!/bin/bash
# Unlabeled skin and keeping ImageNet's features: train -> features -> (evaluate, skin, combos) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
tr=$(s longleaf/8_unlabeled_images/unlabeled_skin/train.sbatch)
fx=$(s --dependency=afterok:"$tr" longleaf/8_unlabeled_images/unlabeled_skin/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/8_unlabeled_images/unlabeled_skin/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fx" longleaf/8_unlabeled_images/unlabeled_skin/skin.sbatch)
co=$(s --dependency=afterok:"$fx" longleaf/8_unlabeled_images/unlabeled_skin/combos.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk":"$co" longleaf/8_unlabeled_images/unlabeled_skin/summarize.sbatch)
echo "$tr,$fx,$ev,$sk,$co,$su"
