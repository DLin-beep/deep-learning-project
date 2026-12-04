#!/bin/bash
#SBATCH --job-name=s45_smoke
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.log

# Smoke test into pilot/out_s45/quick, each step timed in the log: the self-test; seed 0's lesions, the probe and
# held-out lesions and the VisA masks it needs; the pair check; two training steps of one seed of every condition;
# features, localization (checked against the robust-PCA test's own scores), decodability and the stand-in for the
# ImageNet network, two plant seeds and the smoke test's patch-head network; the other targets' evaluation; the gate
# and the summary.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 E15_QUICK=1
gpu_check
E="$PY -I pilot/15_pointing/e15_pointing.py"
run() { echo "== $*"; local t0=$SECONDS; $E "$@"; echo "== $* took $((SECONDS - t0)) s"; }
run selftest
run make --task 0
run check
for i in 0 6 12 18 24 30 36; do run train --task "$i"; done
for i in 0 1 2 31; do run features --task "$i"; done
for i in 0 1 2; do run evaluate --task "$i"; done
for i in 0 1 2 31; do run diagnose --task "$i"; done
run gate
run summarize
