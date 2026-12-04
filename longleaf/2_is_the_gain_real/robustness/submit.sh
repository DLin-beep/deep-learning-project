#!/bin/bash
# The robustness checks (stage 5, e2_robustness.py). Arguments, queued or running job ids to wait for ("-" = already
# finished):
#   submit.sh S3_EXTRACT S4_EXTRACT S4_EVALUATE_EXTRA
# Evaluate tasks 0-2 start now. Task 3 (DINO ViT-S) waits for the extra seeds' features (S4_EXTRACT, the credibility
# chain), and drift for those and the ablation features (S3_EXTRACT, the screen's extension). Summarize waits for
# everything.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
dep() { local d=""; for j in "$@"; do [[ "$j" != "-" ]] && d="$d:$j"; done; [[ -n "$d" ]] && echo "--dependency=afterok$d"; true; }
e0=$(sbatch --parsable --array=0-2 longleaf/2_is_the_gain_real/robustness/evaluate.sbatch)
e3=$(sbatch --parsable --array=3 $(dep "$2") longleaf/2_is_the_gain_real/robustness/evaluate.sbatch)
dr=$(sbatch --parsable $(dep "$1" "$2") longleaf/2_is_the_gain_real/robustness/drift.sbatch)
su=$(sbatch --parsable $(dep "$e0" "$e3" "$dr" "$3") longleaf/2_is_the_gain_real/robustness/summarize.sbatch)
echo "$e0,$e3,$dr,$su"
