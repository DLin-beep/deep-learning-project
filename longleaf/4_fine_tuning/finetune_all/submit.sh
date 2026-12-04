#!/bin/bash
# Full fine-tuning for every backbone x target cell of the screen (stage 2, e4_finetune_all.py). Usage:
#   bash longleaf/4_fine_tuning/finetune_all/submit.sh [screen_evaluate_job_id_if_still_running]
#   cache256 (CPU x3) now; recipe (GPU x12) after cache256 (+ the screen's evaluation); run (GPU x36) after recipe;
#   summarize after run.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
c=$(sbatch --parsable longleaf/4_fine_tuning/finetune_all/cache256.sbatch)
r=$(sbatch --parsable --dependency=afterok:"$c"${1:+:$1} longleaf/4_fine_tuning/finetune_all/recipe.sbatch)
u=$(sbatch --parsable --dependency=afterok:"$r" longleaf/4_fine_tuning/finetune_all/run.sbatch)
s=$(sbatch --parsable --dependency=afterok:"$u" longleaf/4_fine_tuning/finetune_all/summarize.sbatch)
echo "$c,$r,$u,$s"
