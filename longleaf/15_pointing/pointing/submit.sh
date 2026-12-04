#!/bin/bash
# The pointing chain. Run the smoke test first: sbatch .../smoke.sbatch.
#   lesions (CPU x6) -> training of the first two tests (GPU x30) -> features (GPU x37: the baselines and the new
#   networks) -> few-shot evaluation and diagnostics (CPU x37 each) -> the gate (CPU) -> the third test's training
#   (GPU x12), features, evaluation and diagnostics -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
d=longleaf/15_pointing/pointing
s() { sbatch --parsable "$@"; }
mk=$(s $d/make.sbatch)
tr=$(s --array=0-29 --dependency=afterok:"$mk" $d/train.sbatch)
fe=$(s --array=0-36 --dependency=afterok:"$mk":"$tr" $d/features.sbatch)
ev=$(s --array=0-36 --dependency=afterok:"$fe" $d/evaluate.sbatch)
dg=$(s --array=0-36 --dependency=afterok:"$fe" $d/diagnose.sbatch)
ga=$(s --dependency=afterok:"$ev":"$dg" $d/gate.sbatch)
tr3=$(s --array=30-41 --dependency=afterok:"$ga" $d/train.sbatch)
fe3=$(s --array=37-48 --dependency=afterok:"$tr3" $d/features.sbatch)
ev3=$(s --array=37-48 --dependency=afterok:"$fe3" $d/evaluate.sbatch)
dg3=$(s --array=37-48 --dependency=afterok:"$fe3" $d/diagnose.sbatch)
su=$(s --dependency=afterok:"$ev3":"$dg3" $d/summarize.sbatch)
echo "$mk,$tr,$fe,$ev,$dg,$ga,$tr3,$fe3,$ev3,$dg3,$su"
