#!/bin/bash
# Development and the go/no-go check, after the smoke test:
#   data for CUB, Places and PAD-UFES-20 (CPU) -> plain's grids on them (GPU x12) -> plain's choices, dev.json (CPU)
#   -> full fine-tuning from plain and ours (seeds 0-5) on the check's own 600 episodes of PAD-UFES-20 and CUB (GPU x14)
#   -> gonogo.csv and gonogo.txt (CPU). The go/no-go jobs record dev.json's hash.
# The chain stops there. The final grid is submitted separately, with submit_final.sh.
# Usage: bash longleaf/16_adaptation/adaptation/submit_gonogo.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
d=longleaf/16_adaptation/adaptation
s() { sbatch --parsable "$@"; }
da=$(s --array=4-6 $d/data.sbatch)
dv=$(s --array=0-11 --dependency=afterok:"$da" $d/dev_a.sbatch)
ch=$(s --dependency=afterok:"$dv" $d/choose.sbatch)
gn=$(s --array=0-13 --dependency=afterok:"$ch" $d/gonogo.sbatch)
gs=$(s --dependency=afterok:"$gn" $d/gonogo_summary.sbatch)
echo "$da,$dv,$ch,$gn,$gs"
