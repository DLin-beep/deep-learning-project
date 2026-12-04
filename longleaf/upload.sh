#!/bin/bash
# Copy the fine-tuning bundle (code, Plant/Food checkpoints, frozen features and predictions, ImageNet weights;
# about 1.6 GB) from the machine that ran the first pilots to the cluster in one rsync, so you sign in once.
# HAM10000 is downloaded on the cluster.
# Usage:  bash longleaf/upload.sh user@host:/destination

set -euo pipefail
DEST="${1:?usage: bash longleaf/upload.sh user@host:/destination}"
cd "$(dirname "$0")/.."
rsync -av --files-from=longleaf/bundle_files.txt ./ "$DEST/"
echo "uploaded to $DEST"
