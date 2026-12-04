#!/bin/bash
# The lesion-crop test (stage 8, e3_lesion_crop.py): crops -> extract -> evaluate -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
test "$(ls data/ham10000_seg/HAM10000_segmentations_lesion_tschandl | grep -c '_segmentation\.png$')" -eq 10015
cr=$(sbatch --parsable longleaf/3_what_carries_the_gain/lesion_crop/crops.sbatch)
ex=$(sbatch --parsable --dependency=afterok:"$cr" longleaf/3_what_carries_the_gain/lesion_crop/extract.sbatch)
ev=$(sbatch --parsable --dependency=afterok:"$ex" longleaf/3_what_carries_the_gain/lesion_crop/evaluate.sbatch)
su=$(sbatch --parsable --dependency=afterok:"$ev" longleaf/3_what_carries_the_gain/lesion_crop/summarize.sbatch)
echo "$cr,$ex,$ev,$su"
