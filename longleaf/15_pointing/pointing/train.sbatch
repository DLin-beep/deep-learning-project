#!/bin/bash
#SBATCH --job-name=s45_train
#SBATCH --partition=volta-gpu,a100-gpu,l40-gpu
#SBATCH --exclude=g0605
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-29
#SBATCH --output=logs/%x_%A_%a.log

# One condition x seed with the paper's recipe (840 steps of 64 images). Tasks 0-23 are the matched-pairs test
# (pairs_species, pairs_species_bce, pairs_synth, unpaired_synth), 24-29 the patch head (pairs_synth_patch) and 30-41
# the third test (mix3, mix3_adv), which needs the gate's choice.
set -euo pipefail
source longleaf/env.sh
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1
gpu_check
"$PY" -I pilot/15_pointing/e15_pointing.py train --task "$SLURM_ARRAY_TASK_ID"
