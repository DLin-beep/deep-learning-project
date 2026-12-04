#!/bin/bash
# Self-supervision on each organ's own unlabeled images: prepare -> smoke -> train -> features -> evaluate -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
pr=$(s longleaf/8_unlabeled_images/other_organs/prepare.sbatch)
sm=$(s --dependency=afterok:"$pr" longleaf/8_unlabeled_images/other_organs/smoke.sbatch)
tr=$(s --dependency=afterok:"$sm" longleaf/8_unlabeled_images/other_organs/train.sbatch)
fx=$(s --dependency=afterok:"$tr" longleaf/8_unlabeled_images/other_organs/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/8_unlabeled_images/other_organs/evaluate.sbatch)
su=$(s --dependency=afterok:"$ev" longleaf/8_unlabeled_images/other_organs/summarize.sbatch)
echo "$pr,$sm,$tr,$fx,$ev,$su"
