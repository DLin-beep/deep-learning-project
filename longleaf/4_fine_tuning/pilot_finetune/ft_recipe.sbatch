#!/bin/bash
#SBATCH --job-name=l2l_ft_recipe
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log

# Learning rate per k on split 0's validation set only: 5 rates (1e-4 ... 1e-2) x 3 draws x ImageNet / Plant s0 /
# Food s0, frozen BatchNorm, 90 short runs. Resumable: rows already in pilot/out_ft/recipe.json are reused.

set -euo pipefail
source longleaf/env.sh
gpu_check
"$PY" -I archive/paper-v1/4_fine_tuning/e4_pilot_finetune.py recipe
