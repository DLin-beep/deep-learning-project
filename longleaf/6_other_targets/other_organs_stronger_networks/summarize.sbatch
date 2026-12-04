#!/bin/bash
#SBATCH --job-name=s27_summarize
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

#SBATCH --output=logs/%x_%j.log

# Overall and class-group gains and the pre-registered predictions -> pilot/out_s27/summary.txt.
set -euo pipefail
source longleaf/env.sh
"$PY" -I archive/paper-v1/6_other_targets/e6_other_organs_stronger_networks.py summarize
