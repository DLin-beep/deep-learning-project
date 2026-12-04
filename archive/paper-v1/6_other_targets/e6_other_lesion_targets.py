"""Does the recipe carry to other lesion datasets?

The predictions were fixed before any run. No network is retrained. The
existing DINO ViT-S, DINOv2 ViT-S and DINO ViT-B networks (ImageNet-only, PlantVillage healthy vs diseased and
38-class, Food-101) are tested frozen and few-shot on three new lesion targets:
  pad_ufes20    PAD-UFES-20 smartphone skin photos, 6 diagnoses; splits grouped by patient
  hyperkvasir6  HyperKvasir endoscopy: polyps, esophagitis, ulcerative colitis, z-line, pylorus, cecum; by image
  busi_curated  Curated BUSI breast ultrasound: benign / malignant / normal; by image
Steps (SLURM jobs in longleaf/6_other_targets/other_lesion_targets/):
  prepare --task t   download, index and 224 px cache of target t (CPU; t in 0-2)
  features --task i  features of backbone i's networks on the three targets (GPU; i in 0-2)
  evaluate           few-shot tests, gains and the check of the predictions -> pilot/out_s16/summary.txt (CPU)
"""
import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
from common.data import cache_images as _cache_images  # noqa: E402

OUT = P.ROOT / "pilot" / "out_s16"
TARGETS = ["pad_ufes20", "hyperkvasir6", "busi_curated"]
KS = [5, 20]                                   # the rarest classes leave too few images for 50 shots
NETS = {"vits_dino": ["plant_disease2", "plant", "food"], "vits_dinov2": ["plant_disease2", "plant", "food"],
        "vitb_dino": ["plant", "food"]}
SEEDS = {"vits_dino": list(range(6)), "vits_dinov2": list(range(6)), "vitb_dino": list(range(3))}
URLS = {"pad_ufes20": "https://data.mendeley.com/public-api/zip/zr7vgbcyr2/download/1",
        "hyperkvasir6": "https://files.osf.io/v1/resources/mh9sj/providers/osfstorage/5dfb57dea95d73000a3a1940/?zip=",
        "busi_curated": "https://zenodo.org/api/records/19047974/files/Curated%20BUSI.zip/content"}
KVASIR = {"polyps": "polyps", "esophagitis-a": "esophagitis", "esophagitis-b-d": "esophagitis", "z-line": "z-line",
          "pylorus": "pylorus", "cecum": "cecum"}      # plus every ulcerative-colitis grade -> ulcerative colitis


def conditions(b):
    return ["imagenet"] + [f"{s}_s{t}" for s in NETS[b] for t in SEEDS[b]]


# ---------------------------------------------------------------- data
def extract(z, dest):
    """Unzip, refusing any member that would land outside dest."""
    dest = dest.resolve()
    with zipfile.ZipFile(z) as f:
        for m in f.infolist():
            if not (dest / m.filename).resolve().is_relative_to(dest):
                raise ValueError(f"unsafe path in {z}: {m.filename}")
        f.extractall(dest)


def download(t):
    d = P.DATA / t
    d.mkdir(parents=True, exist_ok=True)
    z = d / "download.zip"
    if not z.exists():
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "-o", str(d / "download.part"), URLS[t]], check=True)
        os.replace(d / "download.part", z)
    raw = d / "raw"
    if not raw.exists():
        extract(z, d / "raw.tmp")
        for inner in sorted((d / "raw.tmp").rglob("*.zip")):          # PAD-UFES-20 ships its images as zip parts
            extract(inner, inner.with_suffix(""))
        os.replace(d / "raw.tmp", raw)
    return raw


def table(t, raw):
    """The target's table (columns path, y, group) and its class names."""
    if t == "pad_ufes20":
        meta = pd.read_csv(next(raw.rglob("metadata.csv")))
        files = {p.name: p for p in raw.rglob("*.png")}
        key = lambda i: i if i in files else f"{i}.png"
        meta = meta[[key(i) in files for i in meta.img_id]]
        classes = sorted(meta.diagnostic.unique())
        return pd.DataFrame(dict(path=[str(files[key(i)]) for i in meta.img_id],
                                 y=[classes.index(c) for c in meta.diagnostic], group=meta.patient_id.values)), classes
    if t == "hyperkvasir6":
        rows = []
        for p in sorted(raw.rglob("*.jpg")):
            c = "ulcerative-colitis" if p.parent.name.startswith("ulcerative-colitis") else KVASIR.get(p.parent.name)
            if c:
                rows.append((str(p), c, p.stem))
        classes = sorted({c for _, c, _ in rows})
        return pd.DataFrame(dict(path=[r[0] for r in rows], y=[classes.index(r[1]) for r in rows],
                                 group=[r[2] for r in rows])), classes
    imgs = sorted(p for p in raw.rglob("*.png") if p.parent.name == "images")
    classes = ["benign", "malignant", "normal"]
    return pd.DataFrame(dict(path=[str(p) for p in imgs], y=[classes.index(p.name.split("_")[0]) for p in imgs],
                             group=[p.stem for p in imgs])), classes


def prepare(task):
    t = TARGETS[task]
    cache(t, *table(t, download(t)))


def features(task):
    b = list(NETS)[task]
    for t in TARGETS:
        S4.extract_conditions(b, t, conditions(b))


# ---------------------------------------------------------------- evaluation
def gains(targets):
    """Few-shot tests of every network on the targets, with the gains over ImageNet-only and the gain of healthy vs
    diseased over Food-101."""
    from joblib import Parallel, delayed
    import e5_abnormality_sources as S11
    S1.KS = KS                                        # make_splits draws shots for the module's k values
    data, jobs = {}, []
    for t in targets:
        tab = pd.read_csv(S4.OUT / "cache" / f"{t}_index.csv")
        y, g = tab.y.values, tab.group.values
        nc = int(y.max()) + 1
        splits = S1.make_splits(y, g, nc)
        data[t] = (y, g, nc, splits)
        jobs += [(t, b, c, r) for b in NETS for c in conditions(b) for r in S1.readouts(b)]
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(S1._eval_job)(S4.OUT / b / t / f"feats_{c}.npz", b, c, r, data[t][3], data[t][0], data[t][2], KS)
        for t, b, c, r in jobs)
    res = {}
    for (t, b, c, r), (_, rr) in zip(jobs, out):
        res.setdefault((t, b, c), {}).update(rr)
    rows = []
    for t in targets:
        y, g, nc, splits = data[t]
        yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
        for b in NETS:
            C = {}
            for c in conditions(b):
                S = res[t, b, c]
                C[c] = {}
                for sp in S1.SPLITS:
                    for k in KS:
                        r = max(S1.readouts(b), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
                        C[c][sp, k] = S[f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]
            base = 100 * np.mean([np.mean([C["imagenet"][sp, k][:, yte[sp] == cl].mean() for cl in range(nc)])
                                  for sp in S1.SPLITS for k in KS])
            Bx = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, nc, SEEDS[b])
            comps = [(s, "imagenet") for s in NETS[b]] + ([("plant_disease2", "food")] if "plant_disease2" in NETS[b]
                                                          else [])
            for a, bb in comps:
                rows.append(dict(target=t, backbone=b, imagenet_ba=base, comparison=f"{a} - {bb}",
                                 **S11._gain(Bx, C, a, bb, KS)))
    G = pd.DataFrame(rows)
    G["txt"] = [S11._txt(r) for _, r in G.iterrows()]
    return G


def evaluate():
    G = gains(TARGETS)
    verdict = []
    OUT.mkdir(parents=True, exist_ok=True)
    G.to_csv(OUT / "gains.csv", index=False)
    get = lambda t, b, c: G[(G.target == t) & (G.backbone == b) & (G.comparison == c)].iloc[0]
    for t in TARGETS:
        p1 = all(get(t, b, "plant_disease2 - imagenet").lo > 0 for b in ["vits_dino", "vits_dinov2"])
        p2 = all(get(t, b, "plant_disease2 - food").lo > 0 for b in ["vits_dino", "vits_dinov2"])
        p3 = get(t, "vitb_dino", "plant - imagenet").gain < get(t, "vits_dino", "plant - imagenet").gain
        verdict.append(dict(target=t, P1_beats_imagenet=p1, P2_beats_food=p2, P3_vitb_gains_less=p3))
    V = pd.DataFrame(verdict)
    V.to_csv(OUT / "verdict.csv", index=False)
    n = int((V.P1_beats_imagenet & V.P2_beats_food).sum())
    T = G.pivot_table(index=["target", "comparison"], columns="backbone", values="txt", aggfunc="first")
    base = G.groupby(["target", "backbone"]).imagenet_ba.first().unstack()
    L = ["Generalization test (pilot/6_other_targets/e6_other_lesion_targets.py; predictions in pilot/6_other_targets/plan_other_lesion_targets.md): frozen few-shot, "
         f"k = {KS}, 5 splits x 20 draws; gains in balanced-accuracy points (mean over k, 95% CI, seed x split cells "
         "positive).", "", "ImageNet-only balanced accuracy:\n", base.round(1).to_string(), "",
         "Gains:\n", T.to_string(), "", "Predictions (paired 95% CIs on each target):\n", V.to_string(index=False),
         "", f"P1 and P2 hold for both small ViTs on {n} of {len(TARGETS)} targets: the recipe "
         + ("generalizes." if n >= 2 else "does not generalize by the rule fixed in advance.")]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# The settings are read at call time, since other scripts reassign some of them.
def cache(t, tab, classes):
    """The target's index and 224 px uint8 cache, where e2_credibility.py's loader and feature extractor find them."""
    d = S4.OUT / "cache"
    d.mkdir(parents=True, exist_ok=True)
    tab.to_csv(d / f"{t}_index.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(classes, open(OUT / f"{t}_classes.json", "w"))
    i = _cache_images(list(zip(tab["path"], tab["y"])), d / f"{t}_u8.npy", 128)
    print(f"{t}: {i} images, {tab.group.nunique()} groups; per class "
          f"{dict(zip(classes, np.bincount(tab.y, minlength=len(classes)).tolist()))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "features", "evaluate"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    {"prepare": lambda: prepare(a.task), "features": lambda: features(a.task), "evaluate": evaluate}[a.step]()
