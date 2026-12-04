#!/bin/bash
# The source-size test (stage 13, e5_source_size.py): check -> train -> features -> evaluate -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
ch=$(s longleaf/5_good_sources/source_size/check.sbatch)
tr=$(s --dependency=afterok:"$ch" longleaf/5_good_sources/source_size/train.sbatch)
fe=$(s --dependency=afterok:"$tr" longleaf/5_good_sources/source_size/features.sbatch)
ev=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/source_size/evaluate.sbatch)
su=$(s --dependency=afterok:"$ev" longleaf/5_good_sources/source_size/summarize.sbatch)
echo "$ch,$tr,$fe,$ev,$su"
