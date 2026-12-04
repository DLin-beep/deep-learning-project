"""Does the plant gain come from plant disease in general, or from PlantVillage itself (stage 19)?

The tests and decision rules were fixed before any run. DINO ViT-S, trained as
in e1_screen.py, 6 seeds.
  leaf_disease / leaf_species  Chouhan et al. 2019, "A Database of Leaf Images" (Mendeley hb74ynkjcn v5, CC BY 4.0):
                               single leaves of the 10 species with both classes, letterboxed to 256 px; diseased vs
                               healthy, or species, on the same 1,350 images per seed
Steps (SLURM jobs in longleaf/5_good_sources/second_leaf_dataset/):
  leaf             download, extract and index; letterboxed copies; the fixed held-out set (CPU)
  bgcheck          attention boxes, contact sheets and the background check (GPU)
  check            the samplers (CPU)
  train --task i   one source x seed (GPU; i in 0-11)
  features         new networks on HAM10000 and ISIC 2018 test; new and reference networks on PAD-UFES-20 and HIBA (GPU)
  evaluate         few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  skin             few-shot gains on PAD-UFES-20 and HIBA, k = 5 / 20 (CPU)
  summarize        -> pilot/out_s19/summary.txt (CPU)
"""
import argparse
import itertools
import json
import os
import random
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e5_abnormality_sources as S11    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s19"
B = "vits_dino"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
NEW = S1.STAGE19_SOURCES
RUNS = list(itertools.product(NEW, SEEDS))
CONDS = [f"{s}_s{t}" for s, t in RUNS]
REFS = ["plant_n1350", "plant_disease2"]
SKIN_TESTS = ["pad_ufes20", "hiba_derm"]
LEARNT, CONFOUND, N_HELD = 0.75, 0.80, 25
URL = "https://data.mendeley.com/public-api/zip/hb74ynkjcn/download/5"
SPECIES = {"mango": "Mango", "arjun": "Arjun", "alstonia": "Alstonia Scholaris", "gauva": "Guava", "guava": "Guava",
           "bael": "Bael", "jamun": "Jamun", "jatropha": "Jatropha", "pongamia": "Pongamia Pinnata", "basil": "Basil",
           "pomegranate": "Pomegranate", "lemon": "Lemon", "chinar": "Chinar"}
DROP = ["Bael", "Basil"]                         # one class each, so species would give the label away


# ---------------------------------------------------------------- data
def leaf():
    import e6_other_lesion_targets as G
    import e5_prepare_abnormality_sources as PR
    d = P.DATA / "chouhan"
    d.mkdir(parents=True, exist_ok=True)
    z = d / "download.zip"
    if not z.exists():
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "-o", str(d / "download.part"), URL], check=True)
        os.replace(d / "download.part", z)
    raw = d / "raw"
    if not raw.exists():
        G.extract(z, d / "raw.tmp")
        for inner in sorted((d / "raw.tmp").rglob("*.zip")):
            G.extract(inner, inner.with_suffix(""))
        os.replace(d / "raw.tmp", raw)
    files = sorted(p for p in raw.rglob("*") if p.suffix.lower() in S1.IMG_EXTS)
    OUT.mkdir(parents=True, exist_ok=True)
    tree = pd.Series([str(p.parent.relative_to(raw)) for p in files]).value_counts().sort_index()
    (OUT / "leaf_tree.txt").write_text(tree.to_string())
    print(tree.to_string(), flush=True)
    rows = []
    for p in files:
        folders = " ".join(p.relative_to(raw).parts[:-1]).lower()
        sp = {v for k, v in SPECIES.items() if k in folders}
        cond = "diseased" if "diseased" in folders else "healthy" if "healthy" in folders else None
        rows.append(dict(src=str(p), species=sp.pop() if len(sp) == 1 else None, condition=cond))
    df = pd.DataFrame(rows)
    named = df.species.notna() & df.condition.notna()
    print(f"{len(df)} images, {int(named.sum())} with species and condition from their folders", flush=True)
    assert named.mean() > 0.99, "the folder names do not give species and condition"
    df = df[named & ~df.species.isin(DROP)].reset_index(drop=True)
    df["path"] = [f"{i:05d}.jpg" for i in range(len(df))]
    root = P.DATA / "leaf256"
    root.mkdir(parents=True, exist_ok=True)
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        wh = pool.map(PR._save, [(s, str(root / p), "letterbox") for s, p in zip(df.src, df.path)], chunksize=8)
    df["orig_size"] = [f"{w}x{h}" for w, h in wh]
    rs, held = np.random.RandomState(7), np.zeros(len(df), bool)
    for _, i in sorted(df.groupby(["species", "condition"]).groups.items()):
        held[rs.choice(np.sort(np.asarray(i)), N_HELD, replace=False)] = True
    df["heldout"] = held
    df.to_csv(root / "index.csv", index=False)
    inv = df.pivot_table(index="species", columns="condition", values="path", aggfunc="count")
    txt = (f"Chouhan et al. leaves, 10 species with both classes: {len(df)} images, {int(held.sum())} held out\n"
           + inv.to_string() + "\nphoto sizes: " + str(df.orig_size.value_counts().head(3).to_dict()))
    (OUT / "leaf_inventory.txt").write_text(txt)
    print(txt, flush=True)


@torch.no_grad()
def bgcheck():
    """The background check of e5_lesion_like_sources.py. Logistic regression with 5-fold cross-validation, on
    ImageNet DINO ViT-S CLS features of the letterboxed photo and of the photo with its attention box greyed out (the
    box rule of e5_fruit_crop.py)."""
    import e5_fruit_crop as FC
    import e5_prepare_abnormality_sources as PR
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    root = P.DATA / "leaf256"
    idx = pd.read_csv(root / "index.csv")
    dev = P.device()
    m = S1.build(B, "imagenet").eval().to(dev)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).to(dev) for v in S1.norm_stats(B))
    grey = torch.tensor(P.MEAN).view(3, 1, 1).to(dev)
    feats, boxes = {"full photo": [], "background only (leaf box greyed out)": []}, []
    for s in range(0, len(idx), 256):
        x = FC._load([root / p for p in idx.path[s:s + 256]]).to(dev).float().div_(255)
        bx = [FC.box(a) for a in FC.cls_attention(m, x, mean, std)]
        bg = x.clone()
        for i, b in enumerate(bx):
            x0, y0, x1, y1 = (int(round(v * 224 / 256)) for v in b)
            bg[i, :, y0:y1, x0:x1] = grey
        boxes += bx
        for k, v in zip(feats, [x, bg]):
            feats[k].append(S1.stage_features(B, m, (v - mean) / std)["cls"].float().cpu().numpy())
    tasks = {"diseased vs healthy": (idx.condition == "diseased").values.astype(int),
             "species": pd.factorize(idx.species, sort=True)[0]}
    rows = []
    for (k, F), (task, y) in itertools.product({k: np.concatenate(v) for k, v in feats.items()}.items(),
                                               tasks.items()):
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(F, y)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(F[tr], y[tr])
            pred = clf.predict(F[te])
            rows.append(dict(input=k, task=task, fold=f + 1,
                             ba=np.mean([(pred[y[te] == c] == c).mean() for c in np.unique(y[te])])))
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "leaf_background.csv", index=False)
    side = pd.Series([b[2] - b[0] for b in boxes])
    print(f"attention box side (px of 256): median {side.median():.0f}, 10-90% {side.quantile(0.1):.0f}-"
          f"{side.quantile(0.9):.0f}", flush=True)
    print(D.groupby(["task", "input"]).ba.mean().unstack().round(3).to_string(), flush=True)
    rng = np.random.RandomState(0)
    for c, g in idx.groupby("condition"):
        PR.sheet([str(root / p) for p in rng.permutation(g.path.values)], OUT / "sheets" / f"leaf_{c}.jpg")


# ---------------------------------------------------------------- checks, training, evaluation
def check():
    """Fails before any GPU time if a sampler is wrong."""
    rows = []
    for s in NEW:
        items, classes = S1.source_items(s, random.Random(0))
        files, y = [f for f, _ in items], np.array([c for _, c in items])
        assert len(files) == S1.N_LEAF and len(set(files)) == S1.N_LEAF, f"{s}: {len(files)} images"
        assert all(Path(f).exists() for f in files), f"{s}: a file is missing"
        held = S1.heldout_items(s, items, 0)
        yh = np.array([c for _, c in held])
        assert not {f for f, _ in held} & set(files), f"{s}: held-out overlaps training"
        assert len(set(yh)) == len(classes) == len(set(y)), f"{s}: a class is missing"
        rows.append(dict(source=s, images=len(files), classes=len(classes), heldout=len(held),
                         train_share_1=round(float((y == 1).mean()), 3)))
    for t in (0, 3):
        assert [f for f, _ in S1.source_items("leaf_disease", random.Random(t))[0]] == \
            [f for f, _ in S1.source_items("leaf_species", random.Random(t))[0]], "label sets draw different images"
    tab = S1._leaf_table()
    print(pd.DataFrame(rows).to_string(index=False))
    print("species x condition (images):\n", pd.crosstab(tab.species, tab.condition).to_string())
    print("all samplers OK")


def features():
    for t in ["ham", "isic_test"]:
        S4.extract_conditions(B, t, CONDS)
    for t in SKIN_TESTS:
        S4.extract_conditions(B, t, ["imagenet"] + [S11._name(f, s) for f in NEW + ["plant_n1350"] for s in SEEDS])


def skin():
    """Few-shot gains on PAD-UFES-20 and HIBA, computed as in e5_lesion_like_sources.py."""
    from joblib import Parallel, delayed
    import e6_other_lesion_targets as G
    S1.KS = G.KS                                     # make_splits draws shots for the module's k values
    fams = NEW + ["plant_n1350"]
    conds = ["imagenet"] + [S11._name(f, s) for f in fams for s in SEEDS]
    comps = [(f, "imagenet") for f in fams] + [("leaf_disease", "leaf_species"), ("leaf_disease", "plant_n1350")]
    rows = []
    for t in SKIN_TESTS:
        tab = pd.read_csv(S4.OUT / "cache" / f"{t}_index.csv")
        y, g = tab.y.values, tab.group.values
        nc = int(y.max()) + 1
        splits = S1.make_splits(y, g, nc)
        jobs = [(c, r) for c in conds for r in S1.readouts(B)]
        out = Parallel(n_jobs=S1.cpus(), verbose=2)(
            delayed(S1._eval_job)(S4.OUT / B / t / f"feats_{c}.npz", B, c, r, splits, y, nc, G.KS) for c, r in jobs)
        res = {}
        for (c, r), (_, rr) in zip(jobs, out):
            res.setdefault(c, {}).update(rr)
        yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
        C = {}
        for c in conds:
            S, C[c] = res[c], {}
            for sp, k in itertools.product(S1.SPLITS, G.KS):
                r = max(S1.readouts(B), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
                C[c][sp, k] = S[f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]
        Bx = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, nc, SEEDS)
        rows += [dict(test=t, comparison=f"{a} - {b}", **S11._gain(Bx, C, a, b, G.KS)) for a, b in comps]
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "skin_gains.csv", index=False)
    print(D.to_string(), flush=True)


def summarize():
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    fams = NEW + REFS
    conds = ["imagenet"] + [S11._name(f, t) for f in fams for t in SEEDS]
    ham = S11._correct("ham", conds, yte)
    isic = {}
    for c in conds:
        E = np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz")
        isic[c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"ISIC 2018 test": (isic, S4._boot_ext(len(ye), ye, SEEDS)),
             "HAM10000": (ham, S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7,
                                        SEEDS))}
    comps = [(f, "imagenet") for f in fams] + [("leaf_disease", "leaf_species"), ("leaf_disease", "plant_n1350")]
    G = pd.DataFrame([dict(comparison=f"{a} - {b}", test=t, **S11._gain(Bx, C, a, b, S1.KS))
                      for a, b in comps for t, (C, Bx) in tests.items()])
    G["txt"] = [S11._txt(r) for _, r in G.iterrows()]
    skin = pd.read_csv(OUT / "skin_gains.csv")
    skin["txt"] = [S11._txt(r) for _, r in skin.iterrows()]
    learn = pd.DataFrame([dict(source=f, seed=t, heldout_ba=json.load(open(S1.OUT / B / "ckpt" / f"{f}_s{t}.json"))
                               .get("heldout_ba")) for f in NEW for t in SEEDS])
    learn["heldout_ba"] = learn.heldout_ba.astype(float)
    learnt = learn.groupby("source").heldout_ba.mean()
    ok = lambda *fs: all(learnt.get(f, np.nan) >= LEARNT for f in fs)
    bg = pd.read_csv(OUT / "leaf_background.csv").groupby(["task", "input"]).ba.mean().unstack()
    confounded = bool(bg.loc["diseased vs healthy", "background only (leaf box greyed out)"] >= CONFOUND)

    get = lambda c: G[(G.comparison == c) & (G.test == "ISIC 2018 test")].iloc[0]
    rules = [("L1", "leaf_disease beats ImageNet-only", ["leaf_disease"], get("leaf_disease - imagenet").lo > 0),
             ("L2", "leaf_disease beats leaf_species", NEW, get("leaf_disease - leaf_species").lo > 0),
             ("L3", "leaf_disease within 1 point of PlantVillage at 1,350 (lower CI bound above -1.0)",
              ["leaf_disease"], get("leaf_disease - plant_n1350").lo > -1.0)]
    V = pd.DataFrame([dict(rule=r, test=t, learnt=ok(*n), criterion_met=bool(h), holds=ok(*n) and bool(h))
                      for r, t, n, h in rules]).set_index("rule")
    H = V.holds
    if not ok(*NEW):
        reading = "Not readable: a leaf task was not learnt."
    elif H["L1"] and H["L2"]:
        reading = ("Plant disease in general: another leaf-disease dataset matches PlantVillage." if H["L3"] else
                   "Plant-disease labels transfer from other leaves too, but PlantVillage adds more: part of the "
                   "effect is PlantVillage itself.")
    else:
        reading = ("Leaf photos help, but not through the disease labels." if H["L1"] else
                   "A second plant-disease dataset does not transfer: the effect is PlantVillage itself.")
    if confounded:
        reading += f" Marked as possibly confounded: the background alone predicts the label at >= {CONFOUND}."

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("learnability", learn), ("gains", G), ("verdict", V.reset_index())]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    L = [f"Leaves to Lesions -- stage 19: plant disease, or PlantVillage itself? (DINO ViT-S; seeds {SEEDS}; stage 1's "
         "recipe; tests fixed in pilot/5_good_sources/plan_second_leaf_dataset.md before any run).", "",
         f"Was each source task learnt? Held-out balanced accuracy (needs >= {LEARNT}):\n",
         learn.pivot(index="source", columns="seed", values="heldout_ba").assign(mean=learnt).round(3).to_string(), "",
         "Background check (ImageNet DINO ViT-S CLS features, logistic regression, 5-fold CV; balanced accuracy):\n",
         bg.round(3).to_string(), "",
         "Gains in balanced-accuracy points (mean over k = 5/20/50, 95% CI, seed x split cells positive):\n",
         G.pivot(index="comparison", columns="test", values="txt").reindex([f"{a} - {b}" for a, b in comps])
         .to_string(), "", "Other skin test sets (k = 5/20):\n",
         skin.pivot(index="comparison", columns="test", values="txt").to_string(), "",
         "Pre-registered verdict (ISIC 2018 test):\n", V.to_string(), "", "Reading: " + reading]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["leaf", "bgcheck", "check", "train", "features", "evaluate", "skin", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "evaluate":
        S4.evaluate_conditions(B, "ham", ["imagenet"] + CONDS)
        S4.external(B, ["imagenet"] + CONDS)
    else:
        {"leaf": leaf, "bgcheck": bgcheck, "check": check, "features": features, "skin": skin,
         "summarize": summarize}[a.step]()
