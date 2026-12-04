#!/bin/bash
# The stronger-backbones chain. Run the smoke test first: sbatch .../smoke.sbatch.
# DINOv3 needs its weights first (fetch.sbatch, after accepting the DINOv3 License). Until then its tasks are left out.
#   caches (CPU x12) and plant training (GPU) -> features (GPU) -> few-shot evaluation (CPU) -> summarize.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
d=longleaf/12_stronger_backbones/backbones
if compgen -G ".cache/huggingface/hub/models--timm--vit_large_patch16_dinov3.lvd1689m/snapshots/*/model.safetensors" \
    > /dev/null; then
  train=0-23; feats=0-29; evals=0-29
else
  echo "DINOv3's weights are not fetched: its tasks are left out" >&2
  train=0-11,18-23; feats=0-5,12-29; evals=0-4,10-29
fi
s() { sbatch --parsable "$@"; }
ca=$(s $d/cache.sbatch)
tr=$(s --array="$train" $d/train.sbatch)
fe=$(s --array="$feats" --dependency=afterok:"$ca":"$tr" $d/features.sbatch)
ev=$(s --array="$evals" --dependency=afterok:"$fe" $d/evaluate.sbatch)
su=$(s --dependency=afterok:"$ev" $d/summarize.sbatch)
echo "$ca,$tr,$fe,$ev,$su"
