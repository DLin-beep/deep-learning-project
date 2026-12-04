#!/bin/bash
# Stronger-model comparison chain: fetch -> train -> features -> (evaluate, skin) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
fe=$(s longleaf/7_stronger_networks/stronger_networks/fetch.sbatch)
tr=$(s --dependency=afterok:"$fe" longleaf/7_stronger_networks/stronger_networks/train.sbatch)
fx=$(s --dependency=afterok:"$tr" longleaf/7_stronger_networks/stronger_networks/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/7_stronger_networks/stronger_networks/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fx" longleaf/7_stronger_networks/stronger_networks/skin.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk" longleaf/7_stronger_networks/stronger_networks/summarize.sbatch)
echo "$fe,$tr,$fx,$ev,$sk,$su"
