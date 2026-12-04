#!/bin/bash
#SBATCH --job-name=s40_smoke
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# Smoke test: the self-test, then every step on three small tasks (one split, two draws, 20 episodes, 10 base images per
# class) into pilot/out_s40/quick, with each step's run time in the log, so the full chain's cost can be estimated.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 E10_QUICK=1
gpu_check
E="$PY -I pilot/10_classifiers/e10_classifiers.py"
run() { echo "== $*"; local t0=$SECONDS; $E "$@"; echo "== $* took $((SECONDS - t0)) s"; }
read -r n_tasks n_episodes < <($E tasks)
run selftest
for i in $(seq 0 $((n_tasks - 1))); do run refit --task "$i"; done
run base_cache
for i in 0 1 2 3; do run base --task "$i"; done
for i in $(seq 0 $((n_tasks - 1))); do run dc --task "$i"; done
run atim_alpha
for i in $(seq 0 $((n_tasks - 1))); do run atim --task "$i"; done
for i in $(seq 0 $((n_episodes - 1))); do run episodes --task "$i"; done
run summarize
