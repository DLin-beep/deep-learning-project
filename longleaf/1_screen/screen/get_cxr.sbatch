#!/bin/bash
#SBATCH --job-name=s1_get_cxr
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log

# ChestX-ray14 (Hugging Face mirror alkzar90/NIH-Chest-X-ray-dataset), 4 zips at a time, resuming partial files
# and retrying stalled transfers; then keep only the single-label images of the 7 BSCD-FSL classes.
set -euo pipefail
source longleaf/env.sh
D="$ROOT/data/cxr"
if [[ -f "$D/.done" ]]; then cat "$D/.done"; exit 0; fi
mkdir -p "$D/zips" "$D/images"
cd "$D"
export R=https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data
[[ -f Data_Entry_2017_v2020.csv ]] || curl -sSfL --retry 5 -o Data_Entry_2017_v2020.csv "$R/Data_Entry_2017_v2020.csv"
dl() {
  f="zips/images_$1.zip"
  [[ -f "$f" ]] && return 0
  for attempt in 1 2 3 4 5 6; do
    curl -sSL --retry 5 --retry-delay 10 --speed-time 120 --speed-limit 200000 -C - -o "$f.part" "$R/images/images_$1.zip" && { mv "$f.part" "$f"; echo "got $f"; return 0; }
    echo "retry $1 ($attempt)"; sleep 15
  done
  return 1
}
export -f dl
printf '%s\n' 001 002 003 004 005 006 007 008 009 010 011 012 | xargs -P 4 -I{} bash -c 'dl {}'
"$PY" - <<'PYEOF'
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
PYEOF
n=$(ls images | grep -c '\.png$')
test "$n" -ge 20000
rm -rf zips
echo "$n single-label images in 7 classes" > .done
cat .done
