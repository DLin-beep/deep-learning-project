#!/bin/bash
#SBATCH --job-name=s42_smoke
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

# Smoke test into pilot/out_s42/quick, each step timed in the log: the self-test; caches of 16 images per test; two
# training steps of each new backbone; 16 images of each test through every backbone, checked against timm's own
# forward pass; PAD-UFES-20 and HIBA evaluation and the summary on DINO ViT-S's existing networks (one split, two
# draws). DINOv3 is skipped until its weights are fetched.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 E12_QUICK=1
gpu_check
E="$PY -I pilot/12_stronger_backbones/e12_stronger_backbones.py"
run() { echo "== $*"; local t0=$SECONDS; $E "$@"; echo "== $* took $((SECONDS - t0)) s"; }
run selftest
for i in $(seq 0 11); do run cache --task "$i"; done
for i in 0 6 12 18; do run train --task "$i"; done
for i in $(seq 0 29); do run features --task "$i"; done
for i in 28 29; do run evaluate --task "$i"; done
run summarize
