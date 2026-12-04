#!/bin/bash
# Stronger networks on other organs: features -> evaluate -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
fx=$(s longleaf/6_other_targets/other_organs_stronger_networks/features.sbatch)
ev=$(s --dependency=afterok:"$fx" longleaf/6_other_targets/other_organs_stronger_networks/evaluate.sbatch)
su=$(s --dependency=afterok:"$ev" longleaf/6_other_targets/other_organs_stronger_networks/summarize.sbatch)
echo "$fx,$ev,$su"
