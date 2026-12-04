#!/bin/bash
#SBATCH --job-name=s36_smoke
#SBATCH --partition=l40-gpu,a100-gpu,volta-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.log

# Six steps of each arm on each organ, nothing saved: memory, and that the losses are finite.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_other_organs.py smoke
