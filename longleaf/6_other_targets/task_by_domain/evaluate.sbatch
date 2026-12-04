#!/bin/bash
#SBATCH --job-name=s33_evaluate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.log

# Few-shot correctness on one new target (k = 5 / 20).
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I archive/paper-v1/6_other_targets/e6_task_by_domain.py evaluate --task "$SLURM_ARRAY_TASK_ID"
