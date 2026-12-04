#!/bin/bash
# Confirmatory test on BCN20000: prepare -> dedup -> features -> evaluate -> summarize.
# The PanDerm probe runs alongside.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
pr=$(s longleaf/2_is_the_gain_real/confirmatory_bcn20000/prepare.sbatch)
dd=$(s --dependency=afterok:"$pr" longleaf/2_is_the_gain_real/confirmatory_bcn20000/dedup.sbatch)
fx=$(s --dependency=afterok:"$dd" longleaf/2_is_the_gain_real/confirmatory_bcn20000/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/2_is_the_gain_real/confirmatory_bcn20000/evaluate.sbatch)
pb=$(s longleaf/2_is_the_gain_real/confirmatory_bcn20000/probe.sbatch)
su=$(s --dependency=afterok:"$ev":"$pb" longleaf/2_is_the_gain_real/confirmatory_bcn20000/summarize.sbatch)
echo "$pr,$dd,$fx,$ev,$pb,$su"
