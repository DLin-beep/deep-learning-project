#!/bin/bash
# Plant differences at higher accuracy. Frozen: train -> features -> (evaluate, skin). Fine-tuned, once check has
# passed: recipe -> run, for DINOv2 ViT-B at once and for PanDerm once its new networks are evaluated. Then summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
d=longleaf/7_stronger_networks/plant_differences_at_higher_accuracy
s() { sbatch --parsable "$@"; }
ck=$(s $d/check.sbatch)
tr=$(s $d/train.sbatch)
fx=$(s --dependency=afterok:"$tr" $d/features.sbatch)
ev=$(s --dependency=afterok:"$fx" $d/evaluate.sbatch)
sk=$(s --dependency=afterok:"$fx" $d/skin.sbatch)
rd=$(s --array=0 --dependency=afterok:"$ck" $d/recipe.sbatch)
rp=$(s --array=1 --dependency=afterok:"$ck":"$ev" $d/recipe.sbatch)
fd=$(s --array=0-14 --dependency=afterok:"$rd" $d/run.sbatch)
fp=$(s --array=15-29 --dependency=afterok:"$rp" $d/run.sbatch)
su=$(s --dependency=afterok:"$ev":"$sk":"$fd":"$fp" $d/summarize.sbatch)
echo "$ck,$tr,$fx,$ev,$sk,$rd,$rp,$fd,$fp,$su"
