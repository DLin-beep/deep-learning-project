#!/bin/bash
#SBATCH --job-name=s2_run_extra
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# Fine-tuning of the DINO ViT-S / HAM10000 cell for the extra source seeds 3-5 (from the credibility checks), one draw
# per task.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/4_fine_tuning/e4_finetune_all.py run_extra --task "$SLURM_ARRAY_TASK_ID"
