#!/bin/bash
# Submit the screen (stage 1, e1_screen.py). Usage, from anywhere:
#   bash longleaf/1_screen/screen/submit.sh [source_data_dependency] [target_data_dependency]
# e.g. "6120842_3" (the histopathology download) and "6122252" (the ChestX-ray14 download).
#   train (GPU x48) after the source data; cache (CPU x3) after the target data; extract (GPU x12) after both;
#   evaluate (CPU x12) after extract; attributes (GPU) after train data + cache; summarize after evaluate + attributes.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
sdep=""; [[ $# -ge 1 && -n "$1" ]] && sdep="--dependency=afterok:$1"
tdep=""; [[ $# -ge 2 && -n "$2" ]] && tdep="--dependency=afterok:$2"
tr=$(sbatch --parsable $sdep longleaf/1_screen/screen/train.sbatch)
ca=$(sbatch --parsable $tdep longleaf/1_screen/screen/cache.sbatch)
ex=$(sbatch --parsable --dependency=afterok:"$tr":"$ca" longleaf/1_screen/screen/extract.sbatch)
ev=$(sbatch --parsable --dependency=afterok:"$ex" longleaf/1_screen/screen/evaluate.sbatch)
at=$(sbatch --parsable --dependency=afterok:"$ca"${1:+:$1} longleaf/1_screen/screen/attributes.sbatch)
su=$(sbatch --parsable --dependency=afterok:"$ev":"$at" longleaf/1_screen/screen/summarize.sbatch)
echo "$tr,$ca,$ex,$ev,$at,$su"
