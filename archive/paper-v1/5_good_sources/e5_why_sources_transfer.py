"""Why do some sources transfer (stage 12)?

The tests and decision rules were fixed before any run. DINO ViT-S, trained as
in e1_screen.py, 6 seeds, tested on HAM10000 and the held-out ISIC 2018 test set.
  A   histopathology tiles relabelled: tissue type (histo; seeds 3-5 added), tumour-associated vs not (histo_cancer),
      and an arbitrary grouping with the same balance (histo_arbitrary2). Rule 1 (abnormality labels) against rule 2
      (a coherent object).
  B1  PlantVillage healthy vs diseased over 2 / 5 / 8 species (plant_div2 / 5 / 8; 3,600 images, species-balanced).
  B2  PlantVillage + VisA + cropped FruitNet pooled, labelled abnormal vs normal (pool_abnormal) or by object identity
      (pool_identity), against the three components alone (the networks of e5_abnormality_sources.py).
Steps (SLURM jobs in longleaf/5_good_sources/why_sources_transfer/):
  check                  every sampler: sizes, labels, the same images across label sets, held-out sets (CPU)
  train --task i         one variant x seed (GPU; i in 0-44)
  features               HAM10000 and ISIC 2018 test features (GPU)
  evaluate               few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  summarize              -> pilot/out_s12/summary.txt (CPU)
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e5_abnormality_sources as S11    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s12"
B = "vits_dino"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
NEW = S1.STAGE12_SOURCES
FAMS = ["histo"] + NEW
RUNS = [("histo", t) for t in S4.EXTRA_SEEDS] + list(itertools.product(NEW, SEEDS))
CONDS = [f"{s}_s{t}" for s, t in RUNS]
COMPONENTS = ["plant_disease2", "visa_defect", "fruit_quality_crop"]
SIZE = {s: S1.N_DIV if s in S1.PLANT_DIV else S1.N_SOURCE for s in FAMS}
LEARNT = 0.75


def check():
    """Fails before any GPU time if a sampler is wrong."""
    rows = []
    for s in FAMS:
        items, classes = S1.source_items(s, random.Random(0))
        files, y = [f for f, _ in items], np.array([c for _, c in items])
        assert len(files) == SIZE[s], f"{s}: {len(files)} images, expected {SIZE[s]}"
        assert len(set(files)) == len(files), f"{s}: an image is drawn twice"
        assert y.min() >= 0 and y.max() < len(classes), f"{s}: a label outside the {len(classes)} classes"
        held = S1.heldout_items(s, items, 0)
        yh = np.array([c for _, c in held])
        assert len(held) == 1000 and not set(f for f, _ in held) & set(files), f"{s}: bad held-out set"
        assert len(set(yh)) == len(classes), f"{s}: a class is missing from the held-out set"
        if s == "histo":
            assert set(S1.HISTO_CANCER + S1.HISTO_ARBITRARY) <= set(classes), classes
        rows.append(dict(source=s, images=len(files), classes=len(classes), heldout=len(held),
                         train_share_1=round(float((y == 1).mean()), 3) if len(classes) == 2 else None,
                         heldout_share_1=round(float((yh == 1).mean()), 3) if len(classes) == 2 else None))
    for s in ["histo_cancer", "histo_arbitrary2"]:   # 3 of the 9 equal tissue classes in each group
        assert abs(rows[FAMS.index(s)]["train_share_1"] - 1 / 3) < 1e-3, s
    draw = lambda s: [f for f, _ in S1.source_items(s, random.Random(3))[0]]
    assert draw("histo") == draw("histo_cancer") == draw("histo_arbitrary2"), "histo label sets draw different images"
    assert draw("pool_abnormal") == draw("pool_identity"), "pooled label sets draw different images"
    for s in S1.PLANT_DIV:                       # half healthy and half diseased within every species, species equal
        items, _ = S1.source_items(s, random.Random(0))
        sp = np.array([Path(f).parent.name.split("___")[0] for f, _ in items])
        lab = pd.Series([y for _, y in items])
        assert sorted(set(sp)) == sorted(S1.PLANT_DIV[s]), f"{s}: species {sorted(set(sp))}"
        assert lab.groupby(sp).mean().eq(0.5).all() and pd.Series(sp).value_counts().nunique() == 1, s
    items, names = S1.source_items("pool_identity", random.Random(0))
    parts = pd.Series([names[y].split(":")[0] for _, y in items]).value_counts()
    assert len(names) == 32 and (parts == S1.N_SOURCE // 3).all(), parts.to_dict()
    print(pd.DataFrame(rows).to_string(index=False))
    print("pooled source:", parts.to_dict(), f"{len(names)} identities")
    print("all samplers OK")


def summarize():
    OUT.mkdir(parents=True, exist_ok=True)
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ham_labels = np.concatenate([yte[sp] for sp in S1.SPLITS])
    ye = S4.load_isic("isic_test")[0]["y"].values
    Bh = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7, SEEDS)
    Be = S4._boot_ext(len(ye), ye, SEEDS)
    conds = ["imagenet"] + [S11._name(f, t) for f in FAMS + COMPONENTS for t in SEEDS]
    ham = S11._correct("ham", conds, yte)
    isic = {}
    for c in conds:
        E = np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz")
        isic[c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"HAM10000": (ham, yte, ham_labels, Bh), "ISIC 2018 test": (isic, ye, ye, Be)}

    # learnt? (histo: seeds 3-5 only; seeds 0-2 were trained in e1_screen.py, without a held-out check)
    learn = pd.DataFrame([dict(source=f, seed=t, heldout_ba=json.load(open(S1.OUT / B / "ckpt" / f"{f}_s{t}.json"))
                               .get("heldout_ba")) for f in FAMS for t in SEEDS])
    learn["heldout_ba"] = learn.heldout_ba.astype(float)
    learnt = learn.groupby("source").heldout_ba.mean()
    ok = lambda *fs: all(learnt.get(f, np.nan) >= LEARNT for f in fs)

    # gains
    comps = [(f, "imagenet") for f in FAMS + COMPONENTS] + [
        ("histo_cancer", "histo"), ("histo_cancer", "histo_arbitrary2"), ("histo_arbitrary2", "histo"),
        ("plant_div8", "plant_div2"), ("plant_div5", "plant_div2"), ("plant_div8", "plant_div5"),
        ("pool_abnormal", "pool_identity"), ("pool_abnormal", "plant_disease2")]
    G = [dict(comparison=f"{a} - {b}", test=test, **S11._gain(Bx, C, a, b, S1.KS))
         for a, b in comps for test, (C, _, _, Bx) in tests.items()]
    for test, (C, _, _, Bx) in tests.items():      # B2b: the pool against the mean of its three components
        gg, lo, hi, cells = Bx.gain(lambda t, sp: np.mean([C[f"pool_abnormal_s{t}"][sp, k].mean(0) - np.mean(
            [C[f"{c}_s{t}"][sp, k].mean(0) for c in COMPONENTS], 0) for k in S1.KS], 0))
        G.append(dict(comparison="pool_abnormal - mean of its components", test=test, gain=100 * gg, lo=100 * lo,
                      hi=100 * hi, cells=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    G = pd.DataFrame(G)
    order = [f"{a} - {b}" for a, b in comps] + ["pool_abnormal - mean of its components"]
    get = lambda c: G[(G.comparison == c) & (G.test == "ISIC 2018 test")].iloc[0]
    beats = lambda c: bool(get(c).lo > 0)

    # the bad set, for every network of this experiment against ImageNet-only
    runs, imgs, cls = [], [], []
    for f, (test, (C, ylab, labels, _)) in itertools.product(FAMS, tests.items()):
        row, img, c = S11._bad_set(C, ylab, labels, f, test)
        runs.append(dict(row, test=test, source=f)); imgs.append(dict(img, source=f))
        cls += [dict(x, source=f) for x in c]
    R, I, K = pd.DataFrame(runs), pd.DataFrame(imgs), pd.DataFrame(cls)
    worse = K[K.hi < 0].groupby("source").cls.apply(lambda s: ", ".join(sorted(set(s))))

    # the pre-registered verdict
    pts = [get(f"plant_div{n} - imagenet").gain for n in (2, 5, 8)]
    rules = [("A1", "histo_cancer beats histo and histo_arbitrary2", ["histo_cancer", "histo", "histo_arbitrary2"],
              beats("histo_cancer - histo") and beats("histo_cancer - histo_arbitrary2")),
             ("A2", "histo_cancer beats ImageNet-only", ["histo_cancer"], beats("histo_cancer - imagenet")),
             ("B1", "plant_div8 beats plant_div2", ["plant_div2", "plant_div8"], beats("plant_div8 - plant_div2")),
             ("B1, shape", "monotone in point estimates (div2 <= div5 <= div8)", list(S1.PLANT_DIV),
              pts[0] <= pts[1] <= pts[2]),
             ("B2a", "pool_abnormal beats pool_identity", ["pool_abnormal", "pool_identity"],
              beats("pool_abnormal - pool_identity")),
             ("B2b", "pool_abnormal beats the mean of its components", ["pool_abnormal"],
              beats("pool_abnormal - mean of its components")),
             ("B2c", "pool_abnormal beats plant_disease2", ["pool_abnormal"], beats("pool_abnormal - plant_disease2"))]
    verdict = pd.DataFrame([dict(rule=r, test=t, learnt=ok(*n), ci_above_zero=bool(h), holds=ok(*n) and bool(h))
                            for r, t, n, h in rules]).set_index("rule")
    holds = verdict.holds
    unlearnt = lambda *fs: "Not readable: " + ", ".join(f for f in fs if not ok(f)) + \
        f" not learnt (held-out balanced accuracy < {LEARNT})."
    if not ok("histo_cancer", "histo", "histo_arbitrary2"):
        reading_a = unlearnt("histo_cancer", "histo", "histo_arbitrary2")
    else:
        reading_a = {(True, True): "Abnormality labels suffice; a coherent object is not necessary.",
                     (True, False): "Abnormality labels help even on tiles, but tiles cannot carry a net gain: both "
                                    "rules matter.",
                     (False, True): "Unexpected: some tile property helps; check histo_arbitrary2.",
                     (False, False): "On tiles the labels do not matter: the object (rule 2) is needed for rule 1 to "
                                     "work."}[holds["A1"], holds["A2"]]
    reading_b1 = unlearnt(*S1.PLANT_DIV) if not ok(*S1.PLANT_DIV) else (
        ("More species and diseases raise the gain" if holds["B1"] else "No clear rise from 2 to 8 species")
        + f"; points over ImageNet-only {pts[0]:+.2f} / {pts[1]:+.2f} / {pts[2]:+.2f} for 2 / 5 / 8 species"
        + (" (monotone)." if holds["B1, shape"] else " (not monotone)."))
    reading_b2 = unlearnt("pool_abnormal", "pool_identity") if not ok("pool_abnormal", "pool_identity") else (
        ("Abnormality labels beat identity labels on the pooled images; " if holds["B2a"] else
         "Abnormality labels do not clearly beat identity labels on the pooled images; ") +
        ("the pooled source is a better dataset than PlantVillage alone." if holds["B2c"] else
         "the pooled source does not beat PlantVillage alone" +
         (", but it beats the mean of its parts." if holds["B2b"] else ", nor the mean of its parts.")))

    # write
    for name, df in [("learnability", learn), ("gains", G), ("bad_set_runs", R), ("bad_set_images", I),
                     ("bad_set_classes", K), ("verdict", verdict.reset_index())]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    pct = lambda x: f"{100 * x:.1f}%"
    T = R.merge(I, on=["test", "source"])
    T = T.assign(**{"P(better)": [f"{pct(r.p_better)} [{pct(r.p_lo)}, {pct(r.p_hi)}]" for r in T.itertuples()],
                    "worse by >1 pt": T.p_worse_by_1pt.map(pct),
                    "hurt": [f"{r.hurt_both:.2f}% ({r.hurt_expected:.2f}%)" for r in T.itertuples()],
                    "helped": [f"{r.helped_both:.2f}% ({r.helped_expected:.2f}%)" for r in T.itertuples()]})
    L = [f"Leaves to Lesions -- stage 12: why some sources transfer (DINO ViT-S; seeds {SEEDS}; stage 1's recipe and "
         "protocol; tests fixed in pilot/5_good_sources/plan_why_sources_transfer.md before any run).", "",
         f"Was each source task learnt? Held-out balanced accuracy on the source's own task (needs >= {LEARNT}; "
         "histo: seeds 3-5 only):\n",
         learn.pivot(index="source", columns="seed", values="heldout_ba").reindex(FAMS).assign(mean=learnt)
         .round(3).to_string(), "",
         "Gains in balanced-accuracy points (mean over k = 5/20/50, 95% CI, seed x split cells positive):\n",
         G.assign(txt=[S11._txt(r) for _, r in G.iterrows()]).pivot(index="comparison", columns="test", values="txt")
         .reindex(order).to_string(), "",
         "The bad set, each network against ImageNet-only on the same shots (hurt / helped = % of test images moved "
         ">= 10 points in both halves; chance in brackets):\n"]
    for test in tests:
        L += [f"{test}:", T[T.test == test].set_index("source").reindex(FAMS)[
            ["mean_gain", "P(better)", "worse by >1 pt", "hurt", "helped"]].round(2).to_string(), ""]
    Ki = K[K.test == "ISIC 2018 test"]
    L += ["Change per lesion class on the ISIC test set (points, 95% CI over seeds and images):\n",
          Ki.assign(txt=[f"{r.change:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]" for r in Ki.itertuples()])
          .pivot(index="source", columns="cls", values="txt").reindex(FAMS).to_string(), "",
          "Classes worse with 95% confidence on either test set: "
          + ("; ".join(f"{f}: {w}" for f, w in worse.items()) if len(worse) else "none"), "",
          "Pre-registered verdict (ISIC 2018 test; 'holds' needs the variants learnt and the paired CI above zero):\n",
          verdict.to_string(), "",
          "Reading A (histopathology, rule 1 against rule 2): " + reading_a,
          "Reading B1 (diversity of abnormalities): " + reading_b1,
          "Reading B2 (pooling abnormality datasets): " + reading_b2]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "train", "features", "evaluate", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "check":
        check()
    elif a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "features":
        for t in ["ham", "isic_test"]:
            S4.extract_conditions(B, t, CONDS)
    elif a.step == "evaluate":
        S4.evaluate_conditions(B, "ham", ["imagenet"] + CONDS)
        S4.external(B, ["imagenet"] + CONDS)
    else:
        summarize()
