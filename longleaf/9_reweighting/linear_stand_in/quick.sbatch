#!/bin/bash
#SBATCH --job-name=s37_quick
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.log

# Smoke test: every step on one seed, one split and two draws, into pilot/out_s37/quick.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 S37_QUICK=1
for i in 0 1 2; do "$PY" -I archive/paper-v1/9_reweighting/e9_linear_stand_in.py extract --task $i; done
"$PY" -I archive/paper-v1/9_reweighting/e9_linear_stand_in.py standin
