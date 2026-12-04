#!/bin/bash
# Generalization test chain: prepare (3 targets) -> features (3 backbones) -> evaluate.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
pr=$(s longleaf/6_other_targets/other_lesion_targets/prepare.sbatch)
fe=$(s --dependency=afterok:"$pr" longleaf/6_other_targets/other_lesion_targets/features.sbatch)
ev=$(s --dependency=afterok:"$fe" longleaf/6_other_targets/other_lesion_targets/evaluate.sbatch)
echo "$pr,$fe,$ev"
