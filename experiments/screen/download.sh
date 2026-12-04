#!/bin/bash
set -e
ROOT="$1"
cd "$ROOT/data/ham"
B=https://isic-challenge-data.s3.amazonaws.com/2018
curl -sSfL -o gt.zip $B/ISIC2018_Task3_Training_GroundTruth.zip
curl -sSfL -o lesion_groupings.csv $B/ISIC2018_Task3_Training_LesionGroupings.csv
curl -sSfL -o images.zip $B/ISIC2018_Task3_Training_Input.zip
unzip -q -o gt.zip && unzip -q -o images.zip && rm images.zip gt.zip
echo HAM_DONE
cd "$ROOT/data/food101"
for i in 0000 0001; do curl -sSfL -o $i.parquet "https://huggingface.co/datasets/ethz/food101/resolve/refs%2Fconvert%2Fparquet/default/train/$i.parquet"; done
echo FOOD_DONE
cd "$ROOT/data/plantvillage"
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git repo
cd repo && git sparse-checkout set raw/segmented
echo PV_DONE
