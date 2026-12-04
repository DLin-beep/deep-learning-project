#!/bin/bash
# The linear stand-in: extract and a smoke test, then the stand-in after both, then the summary.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
ex=$(s longleaf/9_reweighting/linear_stand_in/extract.sbatch)
qk=$(s longleaf/9_reweighting/linear_stand_in/quick.sbatch)
st=$(s --dependency=afterok:"$ex":"$qk" longleaf/9_reweighting/linear_stand_in/standin.sbatch)
su=$(s --dependency=afterok:"$st" longleaf/9_reweighting/linear_stand_in/summarize.sbatch)
echo "$ex,$qk,$st,$su"
