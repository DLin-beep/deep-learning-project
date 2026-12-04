#!/bin/bash
#SBATCH --job-name=s46_reap_smoke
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

# Smoke test of REAP option 1 (E16_QUICK=1, into pilot/out_s46/quick/reap): CUB's first 64 classes x 30 images stand in
# for miniImageNet; one epoch from plain and from ours seed 0; the frozen test on 20 images a class of each target, 10
# episodes; the summary (plain stands in for ours).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 E16_QUICK=1
gpu_check
rm -rf pilot/out_s46/quick/reap
E="$PY -I pilot/16_adaptation/e16_reap.py"
$E data
for t in 0 1; do $E train --task $t; done
for t in 0 1; do $E test --task $t; done
$E summary
echo "SMOKE TEST PASSED"
