#!/bin/bash
# Data for the second leaf dataset (stage 19): leaf (download, index, letterboxed copies) -> bgcheck (contact sheets,
# background check). Look at the contact sheets before running submit.sh.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
le=$(s longleaf/5_good_sources/second_leaf_dataset/leaf.sbatch)
bg=$(s --dependency=afterok:"$le" longleaf/5_good_sources/second_leaf_dataset/bgcheck.sbatch)
echo "$le,$bg"
