#!/bin/bash
# The DINO ViT-B/16 replication (stage 6, e2_second_dino.py): train (6) -> extract -> evaluate (3 targets) -> external
# -> summarize. Downloads the DINO ViT-B/16 checkpoint first (login node) if it is missing.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs data/dino
F=data/dino/dino_vitbase16_pretrain.pth
if [[ ! -s "$F" ]]; then
  curl -sSL --retry 5 -o "$F.tmp" https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth
  mv "$F.tmp" "$F"
fi
ls -la "$F"
tr=$(sbatch --parsable longleaf/2_is_the_gain_real/second_dino/train.sbatch)
ex=$(sbatch --parsable --dependency=afterok:"$tr" longleaf/2_is_the_gain_real/second_dino/extract.sbatch)
ev=$(sbatch --parsable --dependency=afterok:"$ex" longleaf/2_is_the_gain_real/second_dino/evaluate.sbatch)
xt=$(sbatch --parsable --dependency=afterok:"$ev" longleaf/2_is_the_gain_real/second_dino/external.sbatch)
su=$(sbatch --parsable --dependency=afterok:"$xt" longleaf/2_is_the_gain_real/second_dino/summarize.sbatch)
echo "$tr,$ex,$ev,$xt,$su"
