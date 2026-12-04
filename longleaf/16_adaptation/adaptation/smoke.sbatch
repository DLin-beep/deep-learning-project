#!/bin/bash
#SBATCH --job-name=s46_smoke
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Smoke test of the first round (E16_QUICK=1, into pilot/out_s46/quick): 16 lesions, two training steps, the
# checkpoint loads, the check runs.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 E16_QUICK=1
gpu_check
rm -rf pilot/out_s46/quick
E="$PY -I pilot/16_adaptation/e16_adaptation.py"
$E make --task 0
$E train --task 0
$E check
echo "SMOKE TEST PASSED"
