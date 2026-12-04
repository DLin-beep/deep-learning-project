#!/bin/bash
# The screen's extension (stage 3), also run by archive/paper-v1/1_screen/e1_screen.py:
#   PlantVillage ablation sources (train: 36 runs) -> extract new conditions + CLIP (15 tasks) -> evaluate (15) and
#   full-data fits (15) -> summarize. Attributes are recomputed for all 10 datasets in parallel.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
module load python/3.12.4
idx=$(.venv/bin/python -I archive/paper-v1/1_screen/e1_screen.py tasks)
tr=$(sbatch --parsable --array="$idx" longleaf/1_screen/screen/train.sbatch)
ex=$(sbatch --parsable --array=0-14 --dependency=afterok:"$tr" longleaf/1_screen/screen/extract.sbatch)
ev=$(sbatch --parsable --array=0-14 --dependency=afterok:"$ex" longleaf/1_screen/screen/evaluate.sbatch)
fd=$(sbatch --parsable --dependency=afterok:"$ex" longleaf/1_screen/screen_full_data/fulldata.sbatch)
at=$(sbatch --parsable longleaf/1_screen/screen/attributes.sbatch)
su=$(sbatch --parsable --dependency=afterok:"$ev":"$fd":"$at" longleaf/1_screen/screen/summarize.sbatch)
echo "$tr,$ex,$ev,$fd,$at,$su"
