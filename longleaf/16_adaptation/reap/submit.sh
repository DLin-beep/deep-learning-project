#!/bin/bash
# REAP option 1. Run it after the smoke test, once you have accepted the ImageNet
# challenge's rules on Kaggle.
#   miniImageNet and the file lists (CPU) -> REAP's source stage from plain and ours (GPU x7) -> its frozen test
#   (GPU x7) -> reap.csv (CPU) -> the final summary again, with REAP's rows (CPU).
# Usage: bash longleaf/16_adaptation/reap/submit.sh [job id of the final grid's summary, if it hasn't finished]
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
d=longleaf/16_adaptation/reap
s() { sbatch --parsable "$@"; }
gm=$(s $d/get_minimagenet.sbatch)
tr=$(s --array=0-6 --dependency=afterok:"$gm" $d/train.sbatch)
te=$(s --array=0-6 --dependency=afterok:"$tr" $d/test.sbatch)
rs=$(s --dependency=afterok:"$te" $d/summary.sbatch)
su=$(s --dependency=afterok:"$rs"${1:+:$1} longleaf/16_adaptation/adaptation/summarize.sbatch)
echo "$gm,$tr,$te,$rs,$su"
