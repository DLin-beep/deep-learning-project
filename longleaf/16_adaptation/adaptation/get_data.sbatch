#!/bin/bash
#SBATCH --job-name=s46_get_data
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log

# The public datasets the adaptation test adds, each into its own new folder: EuroSAT RGB (Zenodo record 7711810,
# 27,000 images), CUB-200-2011 (CaltechDATA, 11,788) and Places365's validation images at 256 px with the standard
# file lists (MIT, 36,500). CropDisease needs a Kaggle token, so get_cropdisease.sbatch fetches it instead.
set -euo pipefail
source longleaf/env.sh

get() {  # url file
  for attempt in 1 2 3 4 5; do
    curl -sSL --retry 5 --retry-delay 10 --speed-time 120 --speed-limit 200000 -C - -o "$2" "$1" && return 0
    echo "retry $2 ($attempt)"; sleep 15
  done
  return 1
}

D="$ROOT/data/eurosat"; mkdir -p "$D" && cd "$D"
if [[ ! -f .done ]]; then
  get "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1" EuroSAT_RGB.zip
  unzip -q -o EuroSAT_RGB.zip && rm EuroSAT_RGB.zip
  n=$(find . -name '*.jpg' | wc -l); test "$n" -eq 27000
  echo "eurosat: $n images in $(find . -name '*.jpg' -printf '%h\n' | sort -u | wc -l) classes" > .done
fi
cat .done

D="$ROOT/data/cub"; mkdir -p "$D" && cd "$D"
if [[ ! -f .done ]]; then
  get "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1" CUB_200_2011.tgz
  tar -xzf CUB_200_2011.tgz --no-same-owner && rm CUB_200_2011.tgz
  n=$(find CUB_200_2011/images -name '*.jpg' | wc -l); test "$n" -eq 11788
  echo "cub: $n images in $(ls CUB_200_2011/images | wc -l) classes" > .done
fi
cat .done

D="$ROOT/data/places365"; mkdir -p "$D" && cd "$D"
if [[ ! -f .done ]]; then
  if [[ ! -d val_256 || $(find val_256 -name '*.jpg' | wc -l) -ne 36500 ]]; then
    get "https://data.csail.mit.edu/places/places365/val_256.tar" val_256.tar
    tar -xf val_256.tar --no-same-owner && rm val_256.tar
  fi
  if [[ ! -f places365_val.txt ]]; then
    get "https://data.csail.mit.edu/places/places365/filelist_places365-standard.tar" filelist.tar
    tar -xf filelist.tar --no-same-owner && rm filelist.tar
  fi
  n=$(find val_256 -name '*.jpg' | wc -l); test "$n" -eq 36500
  test "$(awk 'END {print NR}' places365_val.txt)" -eq 36500     # the lists end without a newline: count records
  echo "places365: $n validation images, $(awk 'END {print NR}' categories_places365.txt) classes" > .done
fi
cat .done
