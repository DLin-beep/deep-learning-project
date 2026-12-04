#!/bin/bash
# Framing-beyond-plants chain: crop -> check -> train -> features -> (evaluate, skin) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
cr=$(s longleaf/5_good_sources/defect_crop/crop.sbatch)
ch=$(s --dependency=afterok:"$cr" longleaf/5_good_sources/defect_crop/check.sbatch)
tr=$(s --dependency=afterok:"$ch" longleaf/5_good_sources/defect_crop/train.sbatch)
fe=$(s --dependency=afterok:"$tr" longleaf/5_good_sources/defect_crop/features.sbatch)
ev=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/defect_crop/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/defect_crop/skin.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk" longleaf/5_good_sources/defect_crop/summarize.sbatch)
echo "$cr,$ch,$tr,$fe,$ev,$sk,$su"
