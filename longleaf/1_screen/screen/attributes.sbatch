#!/bin/bash
#SBATCH --job-name=s1_attributes
#SBATCH --partition=volta-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log

# Attribute (hand-crafted) and ImageNet-feature Frechet distances between the four main sources, the three PlantVillage
# ablations and the three targets.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/1_screen/e1_screen.py attributes
