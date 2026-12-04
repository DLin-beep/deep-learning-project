#!/bin/bash
# The credibility checks (stage 4, e2_credibility.py). The arguments are job ids, still queued or running, that steps
# must wait for (an id that has already left the queue cannot be used as a dependency):
#   submit.sh GET_ISIC TRAIN_EXTRA S1_EVALUATE   ("-" = already finished)
#   cache (2) -> extract (5 backbones) -> evaluate_extra -> external (5) ; probes ; leace -> summarize
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
dep() { local d=""; for j in "$@"; do [[ "$j" != "-" ]] && d="$d:$j"; done; [[ -n "$d" ]] && echo "--dependency=afterok$d"; true; }
ca=$(sbatch --parsable $(dep "$1") longleaf/2_is_the_gain_real/credibility/cache.sbatch)
ex=$(sbatch --parsable $(dep "$ca" "$2") longleaf/2_is_the_gain_real/credibility/extract.sbatch)
ev=$(sbatch --parsable $(dep "$ex") longleaf/2_is_the_gain_real/credibility/evaluate_extra.sbatch)
xt=$(sbatch --parsable $(dep "$ex" "$ev" "$3") longleaf/2_is_the_gain_real/credibility/external.sbatch)
pr=$(sbatch --parsable $(dep "$ex") longleaf/2_is_the_gain_real/credibility/probes.sbatch)
le=$(sbatch --parsable $(dep "$ex") longleaf/2_is_the_gain_real/credibility/leace.sbatch)
su=$(sbatch --parsable $(dep "$xt" "$pr" "$le") longleaf/2_is_the_gain_real/credibility/summarize.sbatch)
echo "$ca,$ex,$ev,$xt,$pr,$le,$su"
