"""Tests the skin result on a third skin dataset, HIBA.

The target is HIBA's dermoscopic images (Hospital Italiano de Buenos Aires; ISIC archive collection 175, CC BY) in 6
diagnoses, with splits grouped by patient. The networks and protocol are those of other_lesion_targets.py. The
predictions were fixed before any run.

Usage, from the project root:
  python -I experiments/other_targets/third_skin_dataset.py STEP
with STEP prepare (CPU), features --task i (GPU; i in 0-2) or evaluate (CPU) -> outputs/other_lesion_targets/third_skin.txt.
"""
import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P        # noqa: E402
import credibility_checks as S4      # noqa: E402
import other_lesion_targets as G   # noqa: E402

T = "hiba_derm"
API = "https://api.isic-archive.com/api/v2/images/search/?collections=175&limit=100"
CLASSES = {"Nevus": "NV", "Basal cell carcinoma": "BCC", "Melanoma, NOS": "MEL", "Squamous cell carcinoma, NOS": "SCC",
           "Seborrheic keratosis": "BKL", "Solar lentigo": "BKL", "Lichen planus like keratosis": "BKL",
           "Solar or actinic keratosis": "AK"}


def prepare():
    d = P.DATA / T / "images"
    d.mkdir(parents=True, exist_ok=True)
    rows, url = [], API
    while url:
        page = json.load(urllib.request.urlopen(url, timeout=60))
        for x in page["results"]:
            m, c = x["metadata"].get("acquisition", {}), x["metadata"].get("clinical", {})
            dx = CLASSES.get(c.get("diagnosis_3") or c.get("diagnosis_2"))
            if m.get("image_type") == "dermoscopic" and dx and c.get("patient_id"):
                rows.append((x["isic_id"], x["files"]["full"]["url"], dx, c["patient_id"]))
        url = page.get("next")

    def fetch(r):
        path = d / f"{r[0]}.jpg"
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(r[1], tmp)
            tmp.replace(path)
        return str(path)

    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(fetch, rows))
    classes = sorted({r[2] for r in rows})
    tab = pd.DataFrame(dict(path=paths, y=[classes.index(r[2]) for r in rows], group=[r[3] for r in rows]))
    G.cache(T, tab, classes)


def evaluate():
    D = G.gains([T])
    G.OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(G.OUT / "third_skin_gains.csv", index=False)
    get = lambda b, c: D[(D.backbone == b) & (D.comparison == c)].iloc[0]
    s1 = get("vits_dino", "plant_disease2 - imagenet").lo > 0 and get("vits_dino", "plant_disease2 - food").lo > 0
    s2 = get("vits_dinov2", "plant - imagenet").lo > 0
    s3 = get("vitb_dino", "plant - imagenet").gain < get("vits_dino", "plant - imagenet").gain
    L = ["Third skin dataset (experiments/other_targets/third_skin_dataset.py; predictions in a written plan): HIBA dermoscopic "
         "images, frozen few-shot, k = 5 / 20, 5 splits x 20 draws; gains in balanced-accuracy points (mean over k, "
         "95% CI, seed x split cells positive).", "",
         "ImageNet-only balanced accuracy: " + ", ".join(f"{b} {v:.1f}" for b, v in
                                                          D.groupby("backbone").imagenet_ba.first().items()), "",
         D.pivot_table(index="comparison", columns="backbone", values="txt", aggfunc="first").to_string(), "",
         f"S1 DINO ViT-S healthy-vs-diseased beats ImageNet-only and Food-101: {bool(s1)}",
         f"S2 DINOv2 ViT-S 38-class PlantVillage beats ImageNet-only: {bool(s2)}",
         f"S3 DINO ViT-B gains less than DINO ViT-S (38-class): {bool(s3)}", "",
         "The skin claim " + ("holds" if s1 else "does not hold") + " on a third dataset (S1)."]
    txt = "\n".join(L)
    (G.OUT / "third_skin.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "features", "evaluate"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "prepare":
        prepare()
    elif a.step == "features":
        b = list(G.NETS)[a.task]
        S4.extract_conditions(b, T, G.conditions(b))
    else:
        evaluate()
