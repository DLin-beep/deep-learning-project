#!/bin/bash
#SBATCH --job-name=s27_features
#SBATCH --partition=volta-gpu,gpu,a100-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# One network (DINOv2 ViT-B, CLIP ViT-L or MONET; ImageNet-only and 6 plant seeds) on the four non-skin targets.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I archive/paper-v1/6_other_targets/e6_other_organs_stronger_networks.py features --net "$SLURM_ARRAY_TASK_ID"
