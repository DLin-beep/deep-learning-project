#!/bin/bash
# Third skin dataset chain: prepare -> features (3 backbones) -> evaluate.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
pr=$(s longleaf/6_other_targets/third_skin_dataset/prepare.sbatch)
fe=$(s --dependency=afterok:"$pr" longleaf/6_other_targets/third_skin_dataset/features.sbatch)
ev=$(s --dependency=afterok:"$fe" longleaf/6_other_targets/third_skin_dataset/evaluate.sbatch)
echo "$pr,$fe,$ev"
