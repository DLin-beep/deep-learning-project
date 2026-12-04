#!/bin/bash
# Plant training on the strongest networks: train -> features -> (evaluate, skin) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
tr=$(s longleaf/7_stronger_networks/clip_monet_plants/train.sbatch)
fx=$(s --dependency=afterok:"$tr" longleaf/7_stronger_networks/clip_monet_plants/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/7_stronger_networks/clip_monet_plants/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fx" longleaf/7_stronger_networks/clip_monet_plants/skin.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk" longleaf/7_stronger_networks/clip_monet_plants/summarize.sbatch)
echo "$tr,$fx,$ev,$sk,$su"
