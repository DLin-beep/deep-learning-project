#!/bin/bash
# Data for the lesion-like sources (stage 18): fish (download, index) -> crop (attention crops, sheets, background
# check), and blotch (COIL-100 copies). Look at the contact sheets before running submit.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
fi=$(s longleaf/5_good_sources/lesion_like_sources/fish.sbatch)
cr=$(s --dependency=afterok:"$fi" longleaf/5_good_sources/lesion_like_sources/crop.sbatch)
bl=$(s longleaf/5_good_sources/lesion_like_sources/blotch.sbatch)
echo "$fi,$cr,$bl"
