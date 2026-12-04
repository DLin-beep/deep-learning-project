#!/bin/bash
# Two independent chains: disease directions (extract -> evaluate)
# and the fine-tuning curve (recipe -> run -> summarize).
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
de=$(s longleaf/3_what_carries_the_gain/disease_directions_and_finetune_curve/dd_extract.sbatch)
dv=$(s --dependency=afterok:"$de" longleaf/3_what_carries_the_gain/disease_directions_and_finetune_curve/dd_evaluate.sbatch)
fr=$(s longleaf/3_what_carries_the_gain/disease_directions_and_finetune_curve/ft_recipe.sbatch)
fn=$(s --dependency=afterok:"$fr" longleaf/3_what_carries_the_gain/disease_directions_and_finetune_curve/ft_run.sbatch)
fs=$(s --dependency=afterok:"$fn" longleaf/3_what_carries_the_gain/disease_directions_and_finetune_curve/ft_summarize.sbatch)
echo "$de,$dv,$fr,$fn,$fs"
