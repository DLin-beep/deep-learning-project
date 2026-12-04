#!/bin/bash
#SBATCH --job-name=s40_episodes
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-10
#SBATCH --output=logs/%x_%A_%a.log

# BSCD-FSL episodes (5-way, 1 and 5 shots, 15 queries, 600 episodes) for one dataset x backbone.

set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
"$PY" -I pilot/10_classifiers/e10_classifiers.py episodes --task "$SLURM_ARRAY_TASK_ID"
