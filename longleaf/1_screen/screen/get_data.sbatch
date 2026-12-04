#!/bin/bash
#SBATCH --job-name=s1_get_data
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/%x_%A_%a.log

# The screen's data, one array task per dataset. Each task is idempotent. It skips a dataset that already has
# data/<name>/.done, and writes .done (with a short summary) only after checking what it downloaded.
#   0 plantvillage  PlantVillage, segmented images only (GitHub spMohanty/PlantVillage-Dataset)
#   1 food101       Food-101 training shards 0-3 (Hugging Face ethz/food101, parquet)
#   2 dtd           Describable Textures Dataset r1.0.1 (Oxford VGG)
#   3 nct           NCT-CRC-HE-100K histopathology patches (Zenodo record 1214456)
#   4 ddr           DDR diabetic-retinopathy grading set (Hugging Face mirror ctmedtech/DDR-dataset, CC BY 4.0)
#   5 cxr           ChestX-ray14 (Hugging Face mirror alkzar90/NIH-Chest-X-ray-dataset); only the single-label
#                   images of the 7 BSCD-FSL classes are kept, the zips are deleted afterwards
#   6 dino          DINO ResNet-50 and ViT-S/16 weights (dl.fbaipublicfiles.com)

set -euo pipefail
source longleaf/env.sh
names=(plantvillage food101 dtd nct ddr cxr dino)
name=${names[$SLURM_ARRAY_TASK_ID]}
D="$ROOT/data/$name"
if [[ -f "$D/.done" ]]; then echo "$name already done:"; cat "$D/.done"; exit 0; fi
mkdir -p "$D"
cd "$D"

case "$name" in
plantvillage)
  rm -rf repo
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git repo
  (cd repo && git sparse-checkout set raw/segmented)
  n=$(ls repo/raw/segmented | wc -l)
  test "$n" -eq 38
  echo "38 classes, $(find repo/raw/segmented -type f | wc -l) images" > .done ;;
food101)
  for i in 0000 0001 0002 0003; do
    curl -sSfL -o "$i.parquet" "https://huggingface.co/datasets/ethz/food101/resolve/refs%2Fconvert%2Fparquet/default/train/$i.parquet"
  done
  echo "4 parquet shards, $(du -sh . | cut -f1)" > .done ;;
dtd)
  curl -sSfL -o dtd.tar.gz https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz
  tar xzf dtd.tar.gz && rm dtd.tar.gz
  n=$(find dtd/images -name '*.jpg' | wc -l)
  test "$n" -eq 5640
  echo "47 classes, $n images" > .done ;;
nct)
  curl -sSfL -o nct.zip https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip
  unzip -q nct.zip && rm nct.zip
  n=$(find . -name '*.tif' | wc -l)
  test "$n" -ge 100000
  echo "9 classes, $n images" > .done ;;
ddr)
  "$PY" -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="ctmedtech/DDR-dataset", repo_type="dataset", allow_patterns=["DR_grading/*"], local_dir=".")'
  n=$(find DR_grading -name '*.jpg' | wc -l)
  test "$n" -eq 13673
  echo "$n graded fundus images, $(du -sh DR_grading | cut -f1)" > .done ;;
cxr)
  R=https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data
  curl -sSfL -o Data_Entry_2017_v2020.csv "$R/Data_Entry_2017_v2020.csv"
  mkdir -p zips images
  for i in 001 002 003 004 005 006 007 008 009 010 011 012; do
    [[ -f "zips/images_$i.zip" ]] || curl -sSfL -o "zips/images_$i.zip.part" "$R/images/images_$i.zip"
    [[ -f "zips/images_$i.zip.part" ]] && mv "zips/images_$i.zip.part" "zips/images_$i.zip"
  done
  "$PY" - <<'EOF'
import csv, os, zipfile
keep7 = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumothorax"]
rows = list(csv.DictReader(open("Data_Entry_2017_v2020.csv")))
want = {r["Image Index"] for r in rows if r["Finding Labels"] in keep7}   # single-label, 7 classes
got = 0
for z in sorted(os.listdir("zips")):
    with zipfile.ZipFile(os.path.join("zips", z)) as f:
        for m in f.namelist():
            b = os.path.basename(m)
            if b in want and not os.path.exists(os.path.join("images", b)):
                with f.open(m) as src, open(os.path.join("images", b), "wb") as dst:
                    dst.write(src.read())
                got += 1
print("wanted", len(want), "extracted", got)
EOF
  n=$(ls images | grep -c '\.png$')
  test "$n" -ge 20000
  rm -rf zips
  echo "$n single-label images in 7 classes" > .done ;;
dino)
  curl -sSfL -o dino_resnet50_pretrain.pth https://dl.fbaipublicfiles.com/dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth
  curl -sSfL -o dino_deitsmall16_pretrain.pth https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth
  echo "2 weight files, $(du -sh . | cut -f1)" > .done ;;
esac
echo "$name done:"; cat "$D/.done"
