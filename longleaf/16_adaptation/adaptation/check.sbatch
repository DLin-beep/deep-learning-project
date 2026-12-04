#!/bin/bash
#SBATCH --job-name=s46_check
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log

# The first round's check: ours must come within 1.0 point of the pointing test's leaves + COIL-100 pair network
# (pairs_synth) on HAM10000 validation, and every seed must pass the learnt check. Otherwise it fails and stops the
# chain.
set -euo pipefail
source longleaf/env.sh
"$PY" -I pilot/16_adaptation/e16_adaptation.py check
