#!/bin/bash
# Where the network looks (stage 7, e3_where_it_looks.py): masks (CPU) and attention (GPU) in parallel -> summarize.
# Argument: queued/running job ids summarize must also wait for (the DINO ViT-B/16 replication's evaluate, for its
# accuracies), or "-".
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
ma=$(sbatch --parsable longleaf/3_what_carries_the_gain/where_it_looks/masks.sbatch)
at=$(sbatch --parsable longleaf/3_what_carries_the_gain/where_it_looks/attention.sbatch)
extra=""; [[ "${1:--}" != "-" ]] && extra=":$1"
su=$(sbatch --parsable --dependency=afterok:"$ma":"$at$extra" longleaf/3_what_carries_the_gain/where_it_looks/summarize.sbatch)
echo "$ma,$at,$su"
