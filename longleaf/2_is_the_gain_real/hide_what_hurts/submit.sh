#!/bin/bash
# Hide what hurts (stage 10, e2_hide_what_hurts.py): evaluate (3 sources, CPU) -> summarize.
# Needs the predictions of keep what helps (stage 9, pilot/out_s9/preds).
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
ev=$(sbatch --parsable longleaf/2_is_the_gain_real/hide_what_hurts/evaluate.sbatch)
su=$(sbatch --parsable --dependency=afterok:"$ev" longleaf/2_is_the_gain_real/hide_what_hurts/summarize.sbatch)
echo "$ev,$su"
