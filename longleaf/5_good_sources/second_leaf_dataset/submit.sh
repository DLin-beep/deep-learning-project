#!/bin/bash
# The second leaf dataset (stage 19, e5_second_leaf_dataset.py): check -> train -> features -> (evaluate, skin)
# -> summarize. Optional argument: a job id that check waits for (e.g. the bgcheck job).
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
ch=$(s ${1:+--dependency=afterok:"$1"} longleaf/5_good_sources/second_leaf_dataset/check.sbatch)
tr=$(s --dependency=afterok:"$ch" longleaf/5_good_sources/second_leaf_dataset/train.sbatch)
fe=$(s --dependency=afterok:"$tr" longleaf/5_good_sources/second_leaf_dataset/features.sbatch)
ev=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/second_leaf_dataset/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/second_leaf_dataset/skin.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk" longleaf/5_good_sources/second_leaf_dataset/summarize.sbatch)
echo "$ch,$tr,$fe,$ev,$sk,$su"
