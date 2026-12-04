#!/bin/bash
#SBATCH --job-name=s26_train
#SBATCH --partition=volta-gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-17
#SBATCH --output=logs/%x_%A_%a.log

# One new network, one seed: unlabeled skin, unlabeled skin + plants, or lighter plants
# (RUNS in archive/paper-v1/8_unlabeled_images/e8_unlabeled_skin.py).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/8_unlabeled_images/e8_unlabeled_skin.py train --task "$SLURM_ARRAY_TASK_ID"
