"""Downloads and prepares VisA and FruitNet, the two abnormality sources of abnormality_sources.py (stage 11).

  VisA (Zou et al., ECCV 2022; CC BY 4.0; github.com/amazon-science/spot-diff): 10,821 images of 12 inspected object
      types, 1,200 of them defective. Each image is letterboxed to 256 x 256 (longer side to 256, black padding), so
      no defect is cropped away.
  FruitNet (Meshram & Patil, Data in Brief 2022; CC BY 4.0; Mendeley Data b6fftwbr2v v3): good- and bad-quality
      photographs of 6 fruits. The "mixed" folder (several fruits per image) is left out. Shorter side to 256, centre
      crop.

Writes data/visa256 and data/fruit256: the jpg files, and an index.csv with a fixed held-out set for the learnability
check (VisA 17 defective + 34 normal images per object type, FruitNet 100 per fruit and quality). Contact sheets go to
outputs/abnormality_sources/sheets and an inventory to outputs/abnormality_sources/inventory.txt. Downloads and extraction resume if interrupted.
Usage (from the project root): python -I experiments/good_sources/prepare_abnormality_sources.py"""
import os
import subprocess
import sys
import tarfile
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P  # noqa: E402

OUT = P.ROOT / "outputs" / "abnormality_sources"
VISA_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
FRUIT_URL = ("https://data.mendeley.com/public-files/datasets/b6fftwbr2v/files/532e56bf-d855-4afd-86fd-2c8c425eb32c/"
             "file_downloaded")
FRUITS = ["apple", "banana", "guava", "lime", "orange", "pomegranate"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SIZE = 256


def fetch(url, path, size):
    """Resumable download; size is the expected number of bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == size:
        return
    subprocess.run(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-sS", "-o", str(path), url], check=True)
    assert path.stat().st_size == size, (path, path.stat().st_size, size)


def extract(archive, dest):
    done = dest / ".extracted"
    if done.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".tar":
        with tarfile.open(archive) as t:          # no absolute paths or ".." (the "data" filter where it exists)
            members = [m for m in t.getmembers() if not (m.name.startswith("/") or ".." in Path(m.name).parts)]
            t.extractall(dest, members=members, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    else:
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    done.touch()


def _save(job):
    """Runs in a worker process: (source file, target file, mode) -> image size before resizing."""
    from PIL import Image, ImageOps
    src, dst, mode = job
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    w, h = img.size
    if mode == "letterbox":
        s = SIZE / max(w, h)
        small = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        out = Image.new("RGB", (SIZE, SIZE))
        out.paste(small, ((SIZE - small.width) // 2, (SIZE - small.height) // 2))
    else:
        s = SIZE / min(w, h)
        small = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.LANCZOS)
        left, top = (small.width - SIZE) // 2, (small.height - SIZE) // 2
        out = small.crop((left, top, left + SIZE, top + SIZE))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, quality=95)
    return w, h


def visa_table(raw):
    rows = []
    for p in sorted(raw.rglob("*")):
        rel = p.relative_to(raw).parts                # [top folder/]{object}/Data/Images/{Normal,Anomaly}/file
        low = [x.lower() for x in rel]
        if p.suffix.lower() not in EXTS or "images" not in low or "data" not in low or low.index("data") == 0:
            continue
        label = {"normal": 0, "anomaly": 1}.get(low[-2])
        if label is None:
            continue
        rows.append(dict(src=str(p), object=rel[low.index("data") - 1], label=label))
    return pd.DataFrame(rows)


def fruit_table(raw):
    rows = []
    for p in sorted(raw.rglob("*")):
        if p.suffix.lower() not in EXTS:
            continue
        low = [x.lower() for x in p.relative_to(raw).parts[:-1]]
        quality = "mixed" if any("mix" in x for x in low) else "bad" if any("bad" in x for x in low) else \
            "good" if any("good" in x for x in low) else None
        fruit = next((f for f in FRUITS if any(f in x for x in low)), None)
        if quality in ("good", "bad") and fruit:
            rows.append(dict(src=str(p), fruit=fruit, quality=quality))
    return pd.DataFrame(rows)


def heldout(df, cols, n_of):
    """A fixed held-out set: n_of(cell) images of every cell, drawn once (seed 123)."""
    rng = np.random.RandomState(123)
    flag = np.zeros(len(df), bool)
    for key, idx in sorted(df.groupby(cols).groups.items()):
        idx = np.sort(np.asarray(idx))
        flag[rng.choice(idx, n_of(key), replace=False)] = True
    return flag


def sheet(paths, dst, n=16, thumb=128):
    from PIL import Image
    side = int(np.ceil(np.sqrt(n)))
    out = Image.new("RGB", (side * thumb, side * thumb), "white")
    for i, p in enumerate(paths[:n]):
        out.paste(Image.open(p).convert("RGB").resize((thumb, thumb)), ((i % side) * thumb, (i // side) * thumb))
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, quality=90)


def prepare(name, url, size, archive, table, cols, mode, n_heldout, out_label):
    raw = P.DATA / name / "raw"
    fetch(url, P.DATA / name / archive, size)
    extract(P.DATA / name / archive, raw)
    df = table(raw)
    root = P.DATA / out_label
    df["path"] = [f"{'/'.join(str(r[c]) for c in cols)}/{i:05d}.jpg"
                  for i, (_, r) in enumerate(df.iterrows())]
    todo = [(r.src, str(root / r.path), mode) for r in df.itertuples() if not (root / r.path).exists()]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        sizes = dict(zip([j[1] for j in todo], pool.map(_save, todo, chunksize=32)))
    df["orig_size"] = [f"{sizes[str(root / p)][0]}x{sizes[str(root / p)][1]}" if str(root / p) in sizes else ""
                       for p in df.path]
    df["heldout"] = heldout(df, cols, n_heldout)
    df.drop(columns="src").to_csv(root / "index.csv", index=False)
    rng = np.random.RandomState(0)
    for key, g in df.groupby(cols):
        sheet([str(root / p) for p in rng.permutation(g.path.values)],
              OUT / "sheets" / f"{out_label}_{'_'.join(str(k) for k in key)}.jpg")
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v = prepare("visa", VISA_URL, 1929840640, "VisA_20220922.tar", visa_table, ["object", "label"], "letterbox",
                lambda key: 17 if key[1] == 1 else 34, "visa256")
    f = prepare("fruitnet", FRUIT_URL, 3253463240, "FruitNetDataset.zip", fruit_table, ["fruit", "quality"], "crop",
                lambda key: 100, "fruit256")
    L = ["Stage 11 sources, as prepared (images; held out for the learnability check in brackets).", "",
         f"VisA: {len(v)} images ({int(v.label.sum())} defective) of {v.object.nunique()} object types; expected "
         "10,821 (1,200 defective) of 12.",
         v.assign(label=v.label.map({0: "normal", 1: "defective"})).pivot_table(
             index="object", columns="label", values="path", aggfunc="count").to_string(),
         "held out: " + str(v[v.heldout].groupby("label").size().to_dict()),
         "original sizes (most common): " + str(v.orig_size.value_counts().head(5).to_dict()), "",
         f"FruitNet: {len(f)} images ({(f.quality == 'bad').sum()} bad) of {f.fruit.nunique()} fruits; the paper reports "
         "11,664 good and 6,788 bad.",
         f.pivot_table(index="fruit", columns="quality", values="path", aggfunc="count").to_string(),
         "held out: " + str(f[f.heldout].groupby("quality").size().to_dict()),
         "original sizes (most common): " + str(f.orig_size.value_counts().head(5).to_dict())]
    txt = "\n".join(L)
    (OUT / "inventory.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
