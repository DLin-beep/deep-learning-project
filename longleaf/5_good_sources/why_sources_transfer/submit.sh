#!/bin/bash
# Why sources transfer (stage 12, e5_why_sources_transfer.py): check -> train -> features -> evaluate -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
ch=$(s longleaf/5_good_sources/why_sources_transfer/check.sbatch)
tr=$(s --dependency=afterok:"$ch" longleaf/5_good_sources/why_sources_transfer/train.sbatch)
fe=$(s --dependency=afterok:"$tr" longleaf/5_good_sources/why_sources_transfer/features.sbatch)
ev=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/why_sources_transfer/evaluate.sbatch)
su=$(s --dependency=afterok:"$ev" longleaf/5_good_sources/why_sources_transfer/summarize.sbatch)
echo "$ch,$tr,$fe,$ev,$su"
