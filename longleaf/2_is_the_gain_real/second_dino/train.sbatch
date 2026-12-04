#!/bin/bash
#SBATCH --job-name=s6_train
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.log

# DINO ViT-B/16 source runs: {PlantVillage, Food-101} x seeds 0-2, the screen's recipe
# (needs data/dino/dino_vitbase16_pretrain.pth).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/2_is_the_gain_real/e2_second_dino.py train --task "$SLURM_ARRAY_TASK_ID"
