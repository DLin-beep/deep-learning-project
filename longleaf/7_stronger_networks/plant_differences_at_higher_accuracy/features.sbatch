#!/bin/bash
#SBATCH --job-name=plantdiff_features
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log

# The new PanDerm networks on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/7_stronger_networks/e7_plant_differences_at_higher_accuracy.py features
