#!/bin/bash
# Longer self-supervision on unlabeled skin: train -> features -> (evaluate, skin) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
tr=$(s longleaf/8_unlabeled_images/longer_self_supervision/train.sbatch)
fx=$(s --dependency=afterok:"$tr" longleaf/8_unlabeled_images/longer_self_supervision/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/8_unlabeled_images/longer_self_supervision/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fx" longleaf/8_unlabeled_images/longer_self_supervision/skin.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk" longleaf/8_unlabeled_images/longer_self_supervision/summarize.sbatch)
echo "$tr,$fx,$ev,$sk,$su"
