#!/bin/bash
#SBATCH --job-name=s33_prepare
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.log

# Download and cache MVTec AD, Oxford Pets or PlantDoc, or fetch HAM10000's body sites (needs internet).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface"
"$PY" -I archive/paper-v1/6_other_targets/e6_task_by_domain.py prepare --task "$SLURM_ARRAY_TASK_ID"
