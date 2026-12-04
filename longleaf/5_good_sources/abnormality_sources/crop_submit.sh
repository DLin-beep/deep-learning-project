#!/bin/bash
# FruitNet background check, after `e5_fruit_crop.py attention` and the preview: crop -> train -> features ->
# evaluate, and crop -> background. The summary also waits for the abnormality sources' own summary, whose job id is
# the first argument.
set -euo pipefail
cd "$(dirname "$0")/../../.."
test -f data/fruit256crop/attention.npy
mkdir -p logs
s() { sbatch --parsable "$@"; }
cr=$(s longleaf/5_good_sources/abnormality_sources/crop.sbatch)
ct=$(s --dependency=afterok:"$cr" longleaf/5_good_sources/abnormality_sources/crop_train.sbatch)
cf=$(s --dependency=afterok:"$ct" longleaf/5_good_sources/abnormality_sources/crop_features.sbatch)
ce=$(s --dependency=afterok:"$cf" longleaf/5_good_sources/abnormality_sources/crop_evaluate.sbatch)
cb=$(s --dependency=afterok:"$cr" longleaf/5_good_sources/abnormality_sources/crop_background.sbatch)
cs=$(s --dependency=afterok:"$ce":"$cb":"$1" longleaf/5_good_sources/abnormality_sources/crop_summarize.sbatch)
echo "$cr,$ct,$cf,$ce,$cb,$cs"
