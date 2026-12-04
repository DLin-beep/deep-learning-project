#!/bin/bash
#SBATCH --job-name=l2l_ft_run
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.log

# One array task per shot draw: 7 networks x 5 splits x k in {10, 50} = 70 fine-tuning runs per task.
# Resumable: finished runs (pilot/out_ft/runs/*.npz) are skipped, so resubmitting only does what is missing.

set -euo pipefail
source longleaf/env.sh
gpu_check
"$PY" -I archive/paper-v1/4_fine_tuning/e4_pilot_finetune.py run --draw "$SLURM_ARRAY_TASK_ID"
