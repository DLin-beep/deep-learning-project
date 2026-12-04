#!/bin/bash
# Submit the whole fine-tuning chain on Longleaf. Each step starts only if the previous one succeeded:
#   prepare (CPU: HAM10000 download if missing, image cache, bootstrap check)
#   -> check (GPU: step 0 reproduces the frozen classifier)
#   -> recipe (GPU: learning rate on validation)
#   -> run (GPU array, one task per shot draw)
#   -> summarize (CPU)
# Usage, from anywhere:  bash longleaf/4_fine_tuning/pilot_finetune/submit_all.sh

set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
p=$(sbatch --parsable longleaf/4_fine_tuning/pilot_finetune/prepare.sbatch)
c=$(sbatch --parsable --dependency=afterok:"$p" longleaf/4_fine_tuning/pilot_finetune/ft_check.sbatch)
r=$(sbatch --parsable --dependency=afterok:"$c" longleaf/4_fine_tuning/pilot_finetune/ft_recipe.sbatch)
a=$(sbatch --parsable --dependency=afterok:"$r" longleaf/4_fine_tuning/pilot_finetune/ft_run.sbatch)
s=$(sbatch --parsable --dependency=afterok:"$a" longleaf/4_fine_tuning/pilot_finetune/ft_summarize.sbatch)
echo "submitted: prepare $p -> check $c -> recipe $r -> run array $a (draws 0-4) -> summarize $s"
echo "progress:  squeue -u \$USER     logs: logs/     results: pilot/out_ft/summary.txt"
