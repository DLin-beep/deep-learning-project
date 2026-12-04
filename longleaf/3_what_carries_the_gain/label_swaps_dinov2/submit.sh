#!/bin/bash
# Label swaps on DINOv2 ViT-B: train -> features -> (evaluate, skin) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
tr=$(s longleaf/3_what_carries_the_gain/label_swaps_dinov2/train.sbatch)
fx=$(s --dependency=afterok:"$tr" longleaf/3_what_carries_the_gain/label_swaps_dinov2/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/3_what_carries_the_gain/label_swaps_dinov2/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fx" longleaf/3_what_carries_the_gain/label_swaps_dinov2/skin.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk" longleaf/3_what_carries_the_gain/label_swaps_dinov2/summarize.sbatch)
echo "$tr,$fx,$ev,$sk,$su"
