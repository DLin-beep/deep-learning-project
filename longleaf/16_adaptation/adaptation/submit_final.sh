#!/bin/bash
# The final grid: protocol A on ISIC, ChestX, EuroSAT and CropDisease, 56 GPU
# tasks (7 networks x 4 targets x 2 shots), then the summary on CPU. Run it once, after the smoke test.
# Usage: bash longleaf/16_adaptation/adaptation/submit_final.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
d=longleaf/16_adaptation/adaptation
s() { sbatch --parsable "$@"; }
fa=$(s --array=0-55 $d/final_a.sbatch)
su=$(s --dependency=afterok:"$fa" $d/summarize.sbatch)
echo "$fa,$su"
