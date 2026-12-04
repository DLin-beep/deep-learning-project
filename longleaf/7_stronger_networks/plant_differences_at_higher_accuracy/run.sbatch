#!/bin/bash
#SBATCH --job-name=plantdiff_run
#SBATCH --partition=volta-gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/%x_%A_%a.log

# Fine-tuning, one network x split x draw per task (7 runs; finished runs are skipped).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/7_stronger_networks/e7_plant_differences_at_higher_accuracy.py run --task "$SLURM_ARRAY_TASK_ID"
