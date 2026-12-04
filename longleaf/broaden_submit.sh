#!/bin/bash
# Four chains together, with their dependencies: referable retinopathy (stage 32), task by domain (33), synthetic
# defects (34) and zero-label anomaly detection (35).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
s() { sbatch --parsable "$@"; }
e32=$(s longleaf/6_other_targets/referable_retinopathy/evaluate.sbatch)
u32=$(s --dependency=afterok:"$e32" longleaf/6_other_targets/referable_retinopathy/summarize.sbatch)
p33=$(s longleaf/6_other_targets/task_by_domain/prepare.sbatch)
t33=$(s --dependency=afterok:"${p33}_3" longleaf/6_other_targets/task_by_domain/train.sbatch)
f33=$(s --dependency=afterok:"$p33":"$t33" longleaf/6_other_targets/task_by_domain/features.sbatch)
e33=$(s --dependency=afterok:"$f33" longleaf/6_other_targets/task_by_domain/evaluate.sbatch)
u33=$(s --dependency=afterok:"$e33" longleaf/6_other_targets/task_by_domain/summarize.sbatch)
p34=$(s longleaf/5_good_sources/synthetic_defects/prepare.sbatch)
t34=$(s --dependency=afterok:"$p34" longleaf/5_good_sources/synthetic_defects/train.sbatch)
f34=$(s --dependency=afterok:"$t34":"$f33" longleaf/5_good_sources/synthetic_defects/features.sbatch)
e34=$(s --dependency=afterok:"$f34" longleaf/5_good_sources/synthetic_defects/evaluate.sbatch)
u34=$(s --dependency=afterok:"$e34" longleaf/5_good_sources/synthetic_defects/summarize.sbatch)
u35=$(s --dependency=afterok:"$f33":"$f34" longleaf/6_other_targets/zero_label/summarize.sbatch)
echo "referable_retinopathy $e32,$u32"
echo "task_by_domain $p33,$t33,$f33,$e33,$u33"
echo "synthetic_defects $p34,$t34,$f34,$e34,$u34"
echo "zero_label $u35"
