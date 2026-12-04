#!/bin/bash
# The abnormality sources (stage 11, e5_abnormality_sources.py): prepare -> train -> features -> evaluate -> {fusion,
# same-shot fine-tuning}. The all-label ceiling (full_recipe -> full_run) needs nothing new and starts at once.
# Summarize waits for everything.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
pr=$(s longleaf/5_good_sources/abnormality_sources/prepare.sbatch)
tr=$(s --dependency=afterok:"$pr" longleaf/5_good_sources/abnormality_sources/train.sbatch)
fe=$(s --dependency=afterok:"$tr" longleaf/5_good_sources/abnormality_sources/features.sbatch)
ev=$(s --dependency=afterok:"$fe" longleaf/5_good_sources/abnormality_sources/evaluate.sbatch)
fu=$(s --dependency=afterok:"$ev" longleaf/5_good_sources/abnormality_sources/fusion.sbatch)
ft=$(s --dependency=afterok:"$ev" longleaf/5_good_sources/abnormality_sources/ft.sbatch)
fr=$(s longleaf/5_good_sources/abnormality_sources/full_recipe.sbatch)
fn=$(s --dependency=afterok:"$fr" longleaf/5_good_sources/abnormality_sources/full_run.sbatch)
su=$(s --dependency=afterok:"$fu":"$ft":"$fn" longleaf/5_good_sources/abnormality_sources/summarize.sbatch)
echo "$pr,$tr,$fe,$ev,$fu,$ft,$fr,$fn,$su"
