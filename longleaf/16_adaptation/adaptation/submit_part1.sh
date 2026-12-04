#!/bin/bash
# The adaptation test's first round: synthetic pairs on COIL-100 views, then the check.
#   lesions (CPU x6) -> training (GPU x6) -> features (GPU x7) -> linear probe (CPU x7) -> check (CPU)
# Run the smoke test first: sbatch longleaf/16_adaptation/adaptation/smoke.sbatch.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
d=longleaf/16_adaptation/adaptation
s() { sbatch --parsable "$@"; }
mk=$(s $d/make.sbatch)
tr=$(s --dependency=afterok:"$mk" $d/train.sbatch)
fe=$(s --dependency=afterok:"$tr" $d/features.sbatch)
ev=$(s --dependency=afterok:"$fe" $d/evaluate.sbatch)
ck=$(s --dependency=afterok:"$ev" $d/check.sbatch)
echo "$mk,$tr,$fe,$ev,$ck"
