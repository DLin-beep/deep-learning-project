#!/bin/bash
# The lesion-like sources (stage 18, e5_lesion_like_sources.py): check -> train -> features -> (evaluate, skin)
# -> summarize. Optional argument: a job id that check waits for (e.g. the blotch job).
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
ch=$(s ${1:+--dependency=afterok:"$1"} longleaf/5_good_sources/lesion_like_sources/check.sbatch)
tr=$(s --dependency=afterok:"$ch" longleaf/5_good_sources/lesion_like_sources/train.sbatch)
fe=$(s --dependency=afterok:"$tr" longleaf/5_good_sources/lesion_like_sources/features.sbatch)
ev=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/lesion_like_sources/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/lesion_like_sources/skin.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk" longleaf/5_good_sources/lesion_like_sources/summarize.sbatch)
echo "$ch,$tr,$fe,$ev,$sk,$su"
