"""Does abnormality training transfer across unrelated domains (task by domain)?

The tests and decision rules were fixed before any run. All networks are DINO ViT-S.
Each source pair is trained on the same images, once with abnormality labels and once with identity labels. The new
targets are MVTec AD (good vs defective), Oxford-IIIT Pets (37 breeds) and PlantDoc.
Steps (SLURM jobs in longleaf/6_other_targets/task_by_domain/):
  prepare --task i   download and cache one target (0 MVTec AD, 1 Oxford Pets, 2 PlantDoc), or (3) HAM10000's body
                     sites from the ISIC Archive (CPU, internet)
  train --task i     skin with diagnosis or body-site labels, one seed (GPU; i in 0-11)
  features --task i  every network on one new target (GPU; i in 0-2)
  evaluate --task i  few-shot correctness on one new target, k = 5 / 20 (CPU; i in 0-2)
  summarize          -> pilot/out_s33/summary.txt (CPU)
"""
import argparse
import itertools
import json
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402
import e6_referable_retinopathy as S32    # noqa: E402
import e6_other_lesion_targets as G   # noqa: E402

OUT = P.ROOT / "pilot" / "out_s33"
SEEDS = S22.SEEDS
B = "vits_dino"
TARGETS = ["mvtec_ad", "oxford_pets", "plantdoc"]
LABEL = {"mvtec_ad": "MVTec AD", "oxford_pets": "Oxford Pets", "plantdoc": "PlantDoc", "isic_test": "ISIC 2018 test"}
MVTEC_HF = "foersben/mvtec-ad"                 # the official links return 404; an exact mirror (same counts)
MVTEC_CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill",
              "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
URLS = {"oxford_pets": ["https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz",
                        "https://thor.robots.ox.ac.uk/datasets/pets/annotations.tar.gz"]}
PLANTDOC_GIT = "https://github.com/pratikkayal/PlantDoc-Dataset"
HAM_API = "https://api.isic-archive.com/api/v2/images/search/?collections=212&limit=100"
SKIN = ["skin_lesion", "skin_site"]
RUNS = list(itertools.product(SKIN, SEEDS))
PAIRS = {"Plants": ("plant_disease2", "plant_species"), "Manufactured objects (VisA)": ("visa_defect", "visa_object"),
         "Fruit (FruitNet, cropped)": ("fruit_quality_crop", "fruit_type_crop"),
         "Objects with painted blotches (COIL-100)": ("coil_blotch", "coil"), "Skin (HAM10000)": ("skin_lesion", "skin_site")}
NETS = {B: ["imagenet", "food"] + [f for pair in PAIRS.values() for f in pair]}
NAMES = {(B, "imagenet"): "ImageNet only", (B, "food"): "Food-101", (B, "plant_disease2"): "Plants, healthy vs diseased",
         (B, "plant_species"): "Plants, species", (B, "visa_defect"): "VisA, defective vs normal",
         (B, "visa_object"): "VisA, object type", (B, "fruit_quality_crop"): "FruitNet, bad vs good",
         (B, "fruit_type_crop"): "FruitNet, fruit type", (B, "coil_blotch"): "COIL-100, blotched vs clean",
         (B, "coil"): "COIL-100, identity", (B, "skin_lesion"): "Skin, diagnosis", (B, "skin_site"): "Skin, body site"}
COMPS = [((B, a), (B, i)) for a, i in PAIRS.values()] + [((B, f), (B, "imagenet")) for f in NETS[B][1:]]


# ---------------------------------------------------------------- data
def _download(url, dest):
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(["curl", "-sSL", "--retry", "3", "-o", str(tmp), url], check=True)
        tmp.replace(dest)


def _extract(archive, into):
    with tarfile.open(archive) as tf:
        tf.extractall(into, filter="data")           # untrusted archive: no absolute paths, links or devices


def _readable(paths):
    from PIL import Image
    ok = []
    for p in paths:
        try:
            with Image.open(p) as im:
                im.convert("RGB").load()
            ok.append(True)
        except Exception:
            ok.append(False)
    return np.array(ok)


def prepare(task):
    if task == 3:
        return ham_sites()
    t = TARGETS[task]
    d = P.DATA / t
    d.mkdir(parents=True, exist_ok=True)
    if t == "mvtec_ad":
        from huggingface_hub import snapshot_download
        snapshot_download(MVTEC_HF, repo_type="dataset", local_dir=d / "src",
                          allow_patterns=[f"{c}/{x}" for c in MVTEC_CATS
                                          for x in ("train/good/*.png", "test/*/*.png", "license.txt")])
        rows = []
        for p in sorted((d / "src").rglob("*.png")):
            parts = p.parts[-4:]                           # category / train|test / good|defect / file
            if parts[0] in MVTEC_CATS and parts[1] in ("train", "test"):
                rows.append(dict(path=str(p), y=int(parts[2] != "good"), category=parts[0], split=parts[1],
                                 defect=parts[2]))
        tab, classes = pd.DataFrame(rows), ["good", "defective"]
    elif t == "oxford_pets":
        for u in URLS[t]:
            _download(u, d / u.rsplit("/", 1)[1])
        if not (d / "src").exists():
            for u in URLS[t]:
                _extract(d / u.rsplit("/", 1)[1], d / "src")
        rows = []
        for line in open(d / "src" / "annotations" / "list.txt"):
            if line.startswith("#"):
                continue
            name, cid = line.split()[:2]
            rows.append(dict(path=str(d / "src" / "images" / f"{name}.jpg"), y=int(cid) - 1,
                             breed=name.rsplit("_", 1)[0]))
        tab = pd.DataFrame(rows)
        classes = [tab[tab.y == c].breed.iloc[0] for c in range(tab.y.max() + 1)]
    else:
        if not (d / "src").exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", PLANTDOC_GIT, str(d / "src")], check=True)
        rows = [dict(path=str(p), cls=p.parent.name) for split in ("train", "test")
                for p in sorted((d / "src" / split).glob("*/*")) if p.suffix.lower() in S1.IMG_EXTS]
        tab = pd.DataFrame(rows)
        keep = tab.cls.value_counts()
        tab = tab[tab.cls.isin(keep[keep >= 40].index)]
        classes = sorted(tab.cls.unique())
        tab["y"] = [classes.index(c) for c in tab.cls]
    ok = _readable(tab.path)
    print(f"{t}: {len(tab)} images, {int((~ok).sum())} unreadable dropped", flush=True)
    tab = tab[ok].reset_index(drop=True)
    tab["group"] = tab.path                          # no subject ids: splits by image
    G.cache(t, tab, classes)


def ham_sites():
    """Body site and diagnosis of every HAM10000 image, from the ISIC Archive's HAM10000 collection."""
    rows, url = [], HAM_API
    while url:
        page = json.load(urllib.request.urlopen(url, timeout=60))
        for x in page["results"]:
            c = x["metadata"].get("clinical", {})
            rows.append(dict(isic_id=x["isic_id"], site=c.get("anatom_site_1") or c.get("anatom_site_general")))
        url = page.get("next")
    d = P.DATA / "ham_sites"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "sites.csv", index=False)
    print(pd.DataFrame(rows).site.value_counts(dropna=False).to_string(), flush=True)


def _skin_table():
    df = P.ham_table().merge(pd.read_csv(P.DATA / "ham_sites" / "sites.csv"), left_on="image", right_on="isic_id")
    df = df[df.site.notna()]
    counts = df.site.value_counts()
    return df[df.site.isin(counts[counts >= 100].index)].reset_index(drop=True)


_source_items = S1.source_items


def source_items(source, rng, n_total=None):
    """The skin pair: the same 5,400 HAM10000 images per seed, labeled by diagnosis or by body site."""
    if source not in SKIN:
        return _source_items(source, rng, n_total)
    df = _skin_table()
    idx = list(range(len(df)))
    rng.shuffle(idx)
    df = df.iloc[idx[:n_total or S1.N_SOURCE]]
    if source == "skin_lesion":
        classes = [c for i, c in enumerate(P.HAM_CLASSES) if (df.y == i).any()]
        return [(p, classes.index(P.HAM_CLASSES[y])) for p, y in zip(df.path, df.y)], classes
    classes = sorted(df.site.unique())
    return [(p, classes.index(s)) for p, s in zip(df.path, df.site)], classes


S1.source_items = source_items                       # e1_screen.py's training loop looks it up at call time


# ---------------------------------------------------------------- evaluation
def features(task):
    S4.extract_conditions(B, TARGETS[task], S22.conds(B))


def evaluate(task):
    S22.SKIN_TESTS = [TARGETS[task]]
    S22.skin()


def isic_gains(comps):
    """The non-skin pairs on the ISIC 2018 test set, from the existing external predictions."""
    ye = S4.load_isic("isic_test")[0]["y"].values
    C = {}
    for b, f in {x for pair in comps for x in pair}:
        for c in ([f] if f == "imagenet" else [f"{f}_s{t}" for t in SEEDS]):
            E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
            C[b, c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    Bx = S4._boot_ext(len(ye), ye, SEEDS)
    return {(a, b): S22._cmp(Bx, C, a, b, S1.KS) for a, b in comps}


def summarize():
    rows, levels = [], []
    for t in TARGETS:
        lv, gn = S32.score_npz(OUT / f"correct_{t}.npz", NETS, NAMES, COMPS, G.KS)
        levels += [dict(test=LABEL[t], network=NAMES[x], ba=v) for x, v in lv.items()]
        rows += [dict(test=LABEL[t], comparison=f"{NAMES[a]} - {NAMES[b]}", **g) for (a, b), g in gn.items()]
    nonskin = [((B, a), (B, i)) for name, (a, i) in PAIRS.items() if not name.startswith("Skin")]
    rows += [dict(test=LABEL["isic_test"], comparison=f"{NAMES[a]} - {NAMES[b]}", **g)
             for (a, b), g in isic_gains(nonskin).items()]
    gains, levels = pd.DataFrame(rows), pd.DataFrame(levels)
    pair_rows = lambda t: gains[(gains.test == LABEL[t]) & gains.comparison.isin(
        [f"{NAMES[a]} - {NAMES[b]}" for a, b in nonskin])]
    skin = gains[(gains.test == LABEL["plantdoc"])
                 & (gains.comparison == f"{NAMES[B, 'skin_lesion']} - {NAMES[B, 'skin_site']}")].iloc[0]
    x1, x2, x3 = int((pair_rows("mvtec_ad").lo > 0).sum()) >= 3, int((pair_rows("oxford_pets").lo > 0).sum()) == 0, \
        bool(skin.lo > 0)
    rules = pd.DataFrame([
        dict(rule="X1", test="MVTec AD: abnormality beats identity for at least 3 of the 4 non-skin pairs", holds=x1),
        dict(rule="X2", test="Oxford Pets: abnormality beats identity for none of the 4 non-skin pairs", holds=x2),
        dict(rule="X3", test="PlantDoc: skin diagnoses beat skin body sites", holds=x3)])
    reading = ("The task, not the domain, transfers: abnormality training helps abnormality targets in unrelated "
               "domains and does not help identity targets." if x1 and x2 else
               "Abnormality training helps generally, not only abnormality targets." if x1 else
               "The abnormality task transfers to skin but not to manufactured defects; the claim stays medical.")
    reading += (" The transfer also runs in reverse, from skin to plants." if x3 else
                " It does not run in reverse: skin diagnoses do not beat body sites on PlantDoc.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    gains["txt"] = [S32.txt(r) for r in gains.to_dict("records")]
    order = [LABEL[t] for t in ["isic_test"] + TARGETS]
    L = ["Leaves to Lesions -- task x domain (DINO ViT-S, frozen few-shot; tests fixed in pilot/6_other_targets/plan_task_by_domain.md before "
         "any run). New targets k = 5/20; ISIC k = 5/20/50 from the existing results.", "",
         "Balanced accuracy (%) on the new targets:\n",
         levels.pivot(index="network", columns="test", values="ba").reindex(list(NAMES.values()))
         [[LABEL[t] for t in TARGETS]].round(1).to_string(), "",
         "Abnormality minus identity labels, same images (and every source minus ImageNet only), in points (95% CI, "
         "seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS])[order].to_string(), "",
         "Pre-registered predictions:\n", rules.set_index("rule").to_string(), "", "Reading: " + reading]
    (OUT / "summary.txt").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "features", "evaluate", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    S22.NETS, S22.OUT = NETS, OUT
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "summarize":
        summarize()
    else:
        {"prepare": prepare, "features": features, "evaluate": evaluate}[a.step](a.task)
