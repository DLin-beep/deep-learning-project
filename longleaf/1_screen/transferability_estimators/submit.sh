#!/bin/bash
# Transferability estimators on the screen: a smoke test, then the scores after it, then the tests.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
qk=$(s longleaf/1_screen/transferability_estimators/quick.sbatch)
sc=$(s --dependency=afterok:"$qk" longleaf/1_screen/transferability_estimators/score.sbatch)
su=$(s --dependency=afterok:"$sc" longleaf/1_screen/transferability_estimators/summarize.sbatch)
echo "$qk,$sc,$su"
