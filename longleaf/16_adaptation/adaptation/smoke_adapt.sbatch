#!/bin/bash
#SBATCH --job-name=s46_smoke_adapt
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

# Smoke test of development, the go/no-go check and the final grid (E16_QUICK=1, into pilot/out_s46/quick): ISIC, CUB
# and PAD-UFES-20 with 3 episodes a shot (and 3 go/no-go episodes); the step-0, block, adapter and lesion checks; every
# development task with two-configuration grids; the choices; the go/no-go tasks and their summary; one final-grid task
# (plain, ISIC 5-shot) and the final summary with the leaderboard comparison (plain stands in for ours).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 E16_QUICK=1
gpu_check
rm -rf pilot/out_s46/quick/data pilot/out_s46/quick/dev_a pilot/out_s46/quick/gonogo pilot/out_s46/quick/dev.json \
       pilot/out_s46/quick/manifests pilot/out_s46/quick/final_a pilot/out_s46/quick/final_c \
       pilot/out_s46/quick/protocol_c.csv pilot/out_s46/quick/summary.txt pilot/out_s46/quick/verdict.json
E="$PY -I pilot/16_adaptation/e16_adaptation.py"
for t in 0 1 2; do $E data --task $t; done
$E step0
for t in 0 1 2 3 4 5 6 7; do $E dev_a --task $t; done
$E choose
for t in 0 1; do $E gonogo --task $t; done
$E gonogo_summary
$E final_a --task 0
$E summarize
echo "SMOKE TEST PASSED"
