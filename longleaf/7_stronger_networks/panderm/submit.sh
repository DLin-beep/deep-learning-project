#!/bin/bash
# PanDerm: check -> train -> features -> (evaluate, skin) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
ck=$(s longleaf/7_stronger_networks/panderm/check.sbatch)
tr=$(s --dependency=afterok:"$ck" longleaf/7_stronger_networks/panderm/train.sbatch)
fx=$(s --dependency=afterok:"$tr" longleaf/7_stronger_networks/panderm/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/7_stronger_networks/panderm/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fx" longleaf/7_stronger_networks/panderm/skin.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk" longleaf/7_stronger_networks/panderm/summarize.sbatch)
echo "$ck,$tr,$fx,$ev,$sk,$su"
