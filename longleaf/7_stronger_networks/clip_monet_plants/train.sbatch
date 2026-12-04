#!/bin/bash
#SBATCH --job-name=s23_train
#SBATCH --partition=gpu,volta-gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.log

# CLIP ViT-L or MONET trained on PlantVillage (38 classes, 5,400 images), one seed, the screen's recipe
# (8 micro-batches of 8 per batch).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/7_stronger_networks/e7_clip_monet_plants.py train --task "$SLURM_ARRAY_TASK_ID"
