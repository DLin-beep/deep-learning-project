#!/bin/bash
# The classifier chain. Run the smoke test first: sbatch .../smoke.sbatch
#   refit (CPU x15) -> alpha-TIM's alpha (GPU) -> alpha-TIM (GPU x15)
#   base images (CPU) -> their features (GPU x4) -> distribution calibration (CPU x15)
#   episodes (CPU x11) after refit and the base features; summarize after everything.
# lesions.sbatch is not part of the chain: it downloads ISIC Archive metadata and is submitted by hand.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
d=longleaf/10_classifiers/classifiers
s() { sbatch --parsable "$@"; }
rf=$(s $d/refit.sbatch)
aa=$(s --dependency=afterok:"$rf" $d/atim_alpha.sbatch)
at=$(s --dependency=afterok:"$aa" $d/atim.sbatch)
bc=$(s $d/base_cache.sbatch)
bf=$(s --dependency=afterok:"$bc" $d/base.sbatch)
dc=$(s --dependency=afterok:"$bf" $d/dc.sbatch)
ep=$(s --dependency=afterok:"$rf":"$bf" $d/episodes.sbatch)
su=$(s --dependency=afterok:"$at":"$dc":"$ep" $d/summarize.sbatch)
echo "$rf,$aa,$at,$bc,$bf,$dc,$ep,$su"
