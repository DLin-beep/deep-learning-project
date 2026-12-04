#!/bin/bash
# Keep what helps (stage 9, e2_keep_what_helps.py): blend_extract (GPU) -> evaluate (3 sources, CPU) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
be=$(sbatch --parsable longleaf/2_is_the_gain_real/keep_what_helps/blend_extract.sbatch)
ev=$(sbatch --parsable --dependency=afterok:"$be" longleaf/2_is_the_gain_real/keep_what_helps/evaluate.sbatch)
su=$(sbatch --parsable --dependency=afterok:"$ev" longleaf/2_is_the_gain_real/keep_what_helps/summarize.sbatch)
echo "$be,$ev,$su"
