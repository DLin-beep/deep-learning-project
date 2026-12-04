#!/bin/bash
#SBATCH --job-name=s26_smoke
#SBATCH --partition=volta-gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=00:30:00

#SBATCH --output=logs/%x_%j.log

# A few steps of each new network, nothing saved: memory, speed, finite losses.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_unlabeled_skin.py smoke
