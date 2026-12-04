#!/bin/bash
# One-time environment setup on the cluster (a login node is fine).
# Usage, from the project root:  bash longleaf/setup_env.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
module load python/3.12.4
python -m venv .venv
"$ROOT/.venv/bin/python" -m pip install --upgrade pip
"$ROOT/.venv/bin/python" -m pip install --requirement longleaf/requirements.txt
"$ROOT/.venv/bin/python" -c 'import torch, torchvision, sklearn, numpy; print(f"torch={torch.__version__} cuda_runtime={torch.version.cuda} torchvision={torchvision.__version__} sklearn={sklearn.__version__} numpy={numpy.__version__}")'
