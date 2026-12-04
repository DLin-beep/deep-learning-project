#!/bin/bash
# Combining features from different sources: evaluate -> summarize (no training).
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
ev=$(s longleaf/7_stronger_networks/combining_features/evaluate.sbatch)
su=$(s --dependency=afterok:"$ev" longleaf/7_stronger_networks/combining_features/summarize.sbatch)
echo "$ev,$su"
