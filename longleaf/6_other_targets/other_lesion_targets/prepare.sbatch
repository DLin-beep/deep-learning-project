#!/bin/bash
#SBATCH --job-name=s16_prepare
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00

#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# Generalization test: download, index and 224 px cache of one new target (PAD-UFES-20, HyperKvasir, Curated BUSI).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/6_other_targets/e6_other_lesion_targets.py prepare --task "$SLURM_ARRAY_TASK_ID"
