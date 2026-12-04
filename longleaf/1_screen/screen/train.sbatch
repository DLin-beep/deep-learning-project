#!/bin/bash
#SBATCH --job-name=s1_train
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-11,36-47,72-83,108-119
#SBATCH --output=logs/%x_%A_%a.log

# Source training on the four main sources: 4 backbones x 4 sources x 3 seeds, 48 runs. The task index counts
# backbone x source x seed over all 12 sources in e1_screen.py, so the main sources are the first 12 indices of each
# backbone's 36. A finished checkpoint is skipped.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/1_screen/e1_screen.py train --task "$SLURM_ARRAY_TASK_ID"
