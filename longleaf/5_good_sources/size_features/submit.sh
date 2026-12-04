#!/bin/bash
# The size-features test (stage 14, e5_size_features.py): prepare -> extract (6 seeds) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
pr=$(s longleaf/5_good_sources/size_features/prepare.sbatch)
ex=$(s --dependency=afterok:"$pr" longleaf/5_good_sources/size_features/extract.sbatch)
su=$(s --dependency=afterok:"$ex" longleaf/5_good_sources/size_features/summarize.sbatch)
echo "$pr,$ex,$su"
