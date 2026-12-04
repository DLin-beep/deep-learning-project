#!/bin/bash
#SBATCH --job-name=l2l_ft_check
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Before any fine-tuning, the network plus its initialised head must reproduce the first pilot's frozen classifier
# (at least 99% of test predictions). The job fails otherwise, so nothing after it starts.

set -euo pipefail
source longleaf/env.sh
gpu_check
"$PY" -I archive/paper-v1/4_fine_tuning/e4_pilot_finetune.py check
