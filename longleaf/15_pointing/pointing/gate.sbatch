#!/bin/bash
#SBATCH --job-name=s45_gate
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

# The first two tests scored; the third test's objective chosen by the plan's rules -> pilot/out_s45/gate.json.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/15_pointing/e15_pointing.py gate
