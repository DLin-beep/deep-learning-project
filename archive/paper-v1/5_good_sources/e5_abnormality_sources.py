"""Does abnormality detection on objects other than leaves transfer to dermoscopy (stage 11)?

What DINO ViT-S takes from PlantVillage comes from the disease task on intact leaves. On the same images, species-only
labels give nothing and healthy-vs-diseased labels give the most. Is the skill detecting lesion-scale abnormalities on
any coherent object, or something specific to plant leaf disease? Two new sources keep the abnormality task and change
the object. Each has an identity-label control on the same images, as species-only labels are for PlantVillage:
  visa_defect / visa_object      VisA, 12 inspected object types: defective vs normal / object type
  fruit_quality / fruit_type     FruitNet, 6 fruits: bad vs good quality / fruit type

DINO ViT-S, 6 seeds, trained with the recipe and source size of e1_screen.py (5,400 images). Evaluation:
  - the few-shot protocol of e1_screen.py on HAM10000 and ChestX-ray14
  - classifiers trained on HAM10000 shots and scored on the held-out ISIC 2018 test set (as in e2_credibility.py)
  - the bad-set measures of e2_almost_surely.py
  - fusion and ensembling with the ImageNet-only network (e2_keep_what_helps.py)
  - fine-tuning on the same shots (e4_finetune_all.py)
The fine-tuned ceiling with all labels is ../4_fine_tuning/e4_full_finetune.py.

The tests were fixed before any result:
  learnt    a source counts only if its held-out balanced accuracy on its own task is >= 0.75 (mean over seeds)
  H1        visa_defect beats ImageNet-only on ISIC (CI > 0) and beats visa_object on the same images (paired CI > 0)
  H2        fruit_quality beats ImageNet-only on ISIC (CI > 0) and beats fruit_type (paired CI > 0)
  reliable  P(run better) >= 80% on both test sets, and no lesion class worse with 95% confidence

Steps (SLURM jobs in longleaf/5_good_sources/abnormality_sources/):
  prepare                download VisA and FruitNet, 256 px copies, index, contact sheets (CPU)
  train --task i         one source variant and seed (GPU; i in 0-23)
  features               HAM10000, ChestX-ray14 and ISIC 2018 test features (GPU)
  evaluate               few-shot predictions on HAM10000 and ChestX-ray14, external predictions on ISIC (CPU)
  fusion --task i        fusion and ensemble with ImageNet for one abnormality source (CPU; i in 0-1)
  ft --task d            same-shot fine-tuning of the abnormality sources, one draw (GPU; d in 0-2)
  summarize              -> pilot/out_s11/summary.txt (CPU)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e4_finetune_all as S2   # noqa: E402
import e2_credibility as S4      # noqa: E402
import e2_keep_what_helps as S9      # noqa: E402

OUT = P.ROOT / "pilot" / "out_s11"
B = "vits_dino"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
NEW = S1.ABNORMALITY_SOURCES
IDENTITY = {"visa_defect": "visa_object", "fruit_quality": "fruit_type"}
ABNORMAL = list(IDENTITY)
REFS = ["plant_disease2", "plant", "plant_species", "food", "coil"]
TARGETS = ["ham", "cxr"]
RUNS = list(itertools.product(NEW, SEEDS))
CONDS = [f"{s}_s{t}" for s, t in RUNS]
LEARNT = 0.75
NAMES = {"visa_defect": "VisA, defective vs normal", "visa_object": "VisA, object type",
         "fruit_quality": "FruitNet, bad vs good", "fruit_type": "FruitNet, fruit type",
         "plant_disease2": "PlantVillage, healthy vs diseased", "plant": "PlantVillage, species x disease",
         "plant_species": "PlantVillage, species only", "food": "Food-101", "coil": "COIL-100", "imagenet": "ImageNet-only"}


def fusion(s):
    S9.ALPHAS = []                 # no weight blends, which added nothing in e2_keep_what_helps.py
    S9.evaluate(s)


def ft(d):
    S2.run(B, "ham", [S2.DRAWS[d]], conds=[f"{s}_s{t}" for s in ABNORMAL for t in SEEDS])


# ---------------------------------------------------------------- summary
def _name(f, t):
    return "imagenet" if f == "imagenet" else f"{f}_s{t}"


def _txt(r):
    return f"{r['gain']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] {r['cells']}"


def _gain(Bx, C, a, b, ks):
    """Paired gain a - b in points (mean over k), with the hierarchical bootstrap. C[cond][sp, k] is draws x images."""
    gg, lo, hi, cells = Bx.gain(lambda t, sp: np.mean([C[_name(a, t)][sp, k].mean(0) - C[_name(b, t)][sp, k].mean(0)
                                                       for k in ks], 0))
    return dict(gain=100 * gg, lo=100 * lo, hi=100 * hi, cells=f"{sum(x > 0 for x in cells)}/{len(cells)}")


def _correct(target, conds, yte):
    """Correctness (draws x test images) at the readout chosen on validation, as in e1_screen.py."""
    import e2_almost_surely as A
    out = {}
    for c in conds:
        Pr = np.load(S1.OUT / B / target / f"preds_{c}.npz")
        out[c] = {(sp, k): A.ham_correct(Pr, sp, k, yte[sp]) for sp in S1.SPLITS for k in S1.KS}
    return out


def _bad_set(C, ylab, labels, name, test):
    import e2_almost_surely as A
    row, _ = A.run_level(C, ylab, name)
    D, a, b = A.per_image(C, name, ham=test == "HAM10000")
    imgs, cls = A.image_level(D, a, b, labels, name, test)
    return row, imgs[0], cls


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
    fams = NEW + REFS
    conds = ["imagenet"] + [_name(f, t) for f in fams for t in SEEDS]
    ham = _correct("ham", conds, yte)
    isic = {}
    for c in conds:
        E = np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz")
        isic[c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"HAM10000": (ham, yte, ham_labels, Bh), "ISIC 2018 test": (isic, ye, ye, Be)}

    # learnt?
    learn = pd.DataFrame([dict(source=f, seed=t, heldout_ba=json.load(open(S1.OUT / B / "ckpt" / f"{f}_s{t}.json"))
                               .get("heldout_ba")) for f in NEW for t in SEEDS])
    learnt = learn.groupby("source").heldout_ba.mean()

    # gains
    comps = [(f, "imagenet") for f in fams] + [(a, IDENTITY[a]) for a in ABNORMAL] + \
        [(a, r) for a in ABNORMAL for r in ["plant_disease2", "food"]]
    G = pd.DataFrame([dict(comparison=f"{a} - {b}", test=test, **_gain(Bx, C, a, b, S1.KS))
                      for a, b in comps for test, (C, _, _, Bx) in tests.items()])
    get = lambda a, b, test: G[(G.comparison == f"{a} - {b}") & (G.test == test)].iloc[0]

    # the bad set, for every source against ImageNet-only
    runs, imgs, cls = [], [], []
    for f, (test, (C, ylab, labels, _)) in itertools.product(fams, tests.items()):
        row, img, c = _bad_set(C, ylab, labels, f, test)
        runs.append(dict(row, test=test, source=f)); imgs.append(dict(img, source=f))
        cls += [dict(x, source=f) for x in c]
    R, I, K = pd.DataFrame(runs), pd.DataFrame(imgs), pd.DataFrame(cls)
    worse = K[K.hi < 0].groupby("source").cls.apply(lambda s: ", ".join(sorted(set(s))))
    reliable = {f: bool((R[R.source == f].p_better >= 0.8).all()) and f not in worse.index for f in fams}

    # fusion and ensemble with ImageNet (e2_keep_what_helps.py), for the abnormality sources
    import e2_bad_set as BS
    S9.ALPHAS = []
    fus = []
    for s in ABNORMAL:
        if not all((S9.OUT / "preds" / f"ens_{s}_s{t}.npz").exists() for t in SEEDS):
            continue
        h, i = BS.correctness(s, yte, ye)
        for m, (test, C, ylab, labels, Bx) in itertools.product(
                ["fusion: chosen input", "ensemble"], [("HAM10000", h, yte, ham_labels, Bh),
                                                       ("ISIC 2018 test", i, ye, ye, Be)]):
            C = dict(C, **{f"{m} ({s})_s{t}": C[f"{m}_s{t}"] for t in SEEDS},
                     **{f"source alone ({s})_s{t}": C[f"source alone_s{t}"] for t in SEEDS})
            row, img, _ = _bad_set(C, ylab, labels, f"{m} ({s})", test)
            fus.append(dict(source=s, method=m, test=test, vs_imagenet=_txt(_gain(Bx, C, f"{m} ({s})", "imagenet",
                                                                                     S1.KS)),
                            vs_source_alone=_txt(_gain(Bx, C, f"{m} ({s})", f"source alone ({s})", S1.KS)),
                            p_better=row["p_better"], p_worse_by_1pt=row["p_worse_by_1pt"],
                            hurt=img["hurt_both"], helped=img["helped_both"]))

    # same-shot fine-tuning (e4_finetune_all.py; HAM10000 test lesions, k = 20 / 50, 3 draws)
    rd = S2.OUT / B / "ham" / "runs"
    ftf = ["imagenet"] + [r for r in ["plant_disease2", "plant", "food"] if r in REFS] + ABNORMAL
    ftrows = []
    if all((rd / S2.run_name(_name(f, t), sp, k, d)).exists() for f in ftf for t in SEEDS for sp in S1.SPLITS
           for k in S2.KS for d in S2.DRAWS):
        CB = {}
        for f, t in itertools.product(ftf, SEEDS):
            c = _name(f, t)
            S = S2.frozen_preds(B, "ham", c)
            for sp, k in itertools.product(S1.SPLITS, S2.KS):
                r = S2.chosen_readout(S, B, sp, k)
                CB.setdefault(f"{c}|frozen", {})[sp, k] = S[f"{r}|{sp}|{k}|test_pred"][S2.DRAWS] == yte[sp][None]
                CB.setdefault(f"{c}|ft", {})[sp, k] = np.stack(
                    [np.load(rd / S2.run_name(c, sp, k, d))["pred"] for d in S2.DRAWS]) == yte[sp][None]
        for f, mode in itertools.product(ftf[1:], ["frozen", "ft"]):
            C = {**{_name(f, t): CB[f"{_name(f, t)}|{mode}"] for t in SEEDS}, "imagenet": CB[f"imagenet|{mode}"]}
            ftrows.append(dict(source=f, mode="fine-tuned" if mode == "ft" else "frozen, same draws",
                               vs_imagenet=_txt(_gain(Bh, C, f, "imagenet", S2.KS))))

    # ChestX-ray14 (secondary)
    cx = []
    fc = [f for f in fams if all((S1.OUT / B / "cxr" / f"preds_{_name(f, t)}.npz").exists() for t in SEEDS)]
    if fc and (S1.OUT / B / "cxr" / "preds_imagenet.npz").exists():
        tabc, _ = S1.load_target("cxr")
        yc, gc = tabc["y"].values, tabc["group"].values
        nc = S1.n_classes("cxr")
        spc = S1.make_splits(yc, gc, nc)
        ytc = {sp: yc[spc[sp]["te"]] for sp in S1.SPLITS}
        Bc = S4.BootS(ytc, {sp: pd.factorize(gc[spc[sp]["te"]])[0] for sp in S1.SPLITS}, nc, SEEDS)
        Cc = _correct("cxr", ["imagenet"] + [_name(f, t) for f in fc for t in SEEDS], ytc)
        cx = [dict(comparison=f"{a} - {b}", **_gain(Bc, Cc, a, b, S1.KS))
              for a, b in [(f, "imagenet") for f in fc] + [(a, IDENTITY[a]) for a in ABNORMAL
                                                          if a in fc and IDENTITY[a] in fc]]

    # the pre-registered verdict
    verdict = {}
    for a in ABNORMAL:
        ok_learnt = bool(learnt.get(a, np.nan) >= LEARNT and learnt.get(IDENTITY[a], np.nan) >= LEARNT)
        beats_in, beats_id = get(a, "imagenet", "ISIC 2018 test").lo > 0, get(a, IDENTITY[a], "ISIC 2018 test").lo > 0
        verdict[a] = dict(learnt=ok_learnt, beats_imagenet=bool(beats_in), beats_identity=bool(beats_id),
                          holds=bool(ok_learnt and beats_in and beats_id))
    h1, h2 = verdict["visa_defect"], verdict["fruit_quality"]
    if not h1["learnt"] or not h2["learnt"]:
        reading = "Not readable as planned: " + " and ".join(
            f"{NAMES[a]} was not learnt (held-out balanced accuracy < {LEARNT})" for a in ABNORMAL
            if not verdict[a]["learnt"]) + "; that arm is uninformative, not a failed transfer."
    else:
        reading = {(True, True): "Detecting abnormalities on objects transfers to dermoscopy, whatever the object.",
                   (False, True): "It needs biological lesions on an organ (leaves, fruit), not abnormalities in general.",
                   (True, False): "Unexpected (manufactured objects but not fruit): check learnability and imaging "
                                  "differences before reading it.",
                   (False, False): "The effect is specific to plant leaf disease (PlantVillage)."}[h1["holds"], h2["holds"]]

    # write
    for name, df in [("learnability", learn), ("gains", G), ("bad_set_runs", R), ("bad_set_images", I),
                     ("bad_set_classes", K), ("fusion", pd.DataFrame(fus)), ("finetune", pd.DataFrame(ftrows)),
                     ("cxr", pd.DataFrame(cx))]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    pct = lambda x: f"{100 * x:.1f}%"
    L = [f"Leaves to Lesions -- stage 11: abnormality detection on other objects (DINO ViT-S; seeds {SEEDS}; stage 1's "
         "recipe and protocol; tests fixed in pilot/5_good_sources/plan_abnormality_sources.md).", "",
         f"Was each source task learnt? Held-out balanced accuracy on the source's own task (needs >= {LEARNT}):\n",
         learn.pivot(index="source", columns="seed", values="heldout_ba").assign(mean=learnt).round(3).to_string(), "",
         "Gains in balanced-accuracy points (mean over k = 5/20/50, 95% CI, seed x split cells positive):\n",
         G.assign(txt=[_txt(r) for _, r in G.iterrows()]).pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{a} - {b}" for a, b in comps]).to_string(), "",
         "The bad set, each source against ImageNet-only on the same shots (hurt / helped = % of test images moved >= "
         "10 points in both halves; chance in brackets):\n"]
    T = R.merge(I, on=["test", "source"])
    T = T.assign(**{"P(better)": [f"{pct(r.p_better)} [{pct(r.p_lo)}, {pct(r.p_hi)}]" for r in T.itertuples()],
                    "worse by >1 pt": T.p_worse_by_1pt.map(pct),
                    "hurt": [f"{r.hurt_both:.2f}% ({r.hurt_expected:.2f}%)" for r in T.itertuples()],
                    "helped": [f"{r.helped_both:.2f}% ({r.helped_expected:.2f}%)" for r in T.itertuples()]})
    for test in tests:
        L += [f"{test}:", T[T.test == test].set_index("source").reindex(fams)[
            ["mean_gain", "P(better)", "worse by >1 pt", "hurt", "helped"]].round(2).to_string(), ""]
    Ki = K[K.test == "ISIC 2018 test"]
    L += ["Change per lesion class on the ISIC test set (points, 95% CI over seeds and images):\n",
          Ki.assign(txt=[f"{r.change:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]" for r in Ki.itertuples()])
          .pivot(index="source", columns="cls", values="txt").reindex(fams).to_string(), "",
          "Classes worse with 95% confidence on either test set: "
          + ("; ".join(f"{f}: {w}" for f, w in worse.items()) if len(worse) else "none"),
          "Reliable (P(better) >= 80% on both test sets, no class worse): "
          + ", ".join(f for f in fams if reliable[f]), ""]
    if fus:
        L += ["Stage 9's fusion and ensemble with ImageNet (validation-chosen):\n",
              pd.DataFrame(fus).assign(p_better=lambda d: d.p_better.map(pct), p_worse_by_1pt=lambda d:
                                       d.p_worse_by_1pt.map(pct)).round(2).to_string(index=False), ""]
    if ftrows:
        L += ["Same-shot fine-tuning (stage 2's recipe; HAM10000 test lesions, k = 20 / 50, 3 draws), gain over "
              "ImageNet-only treated the same way:\n", pd.DataFrame(ftrows).to_string(index=False), ""]
    if cx:
        L += ["ChestX-ray14 (secondary):\n", pd.DataFrame(cx).assign(txt=[_txt(r) for r in cx])[["comparison", "txt"]]
              .to_string(index=False), ""]
    L += ["Pre-registered verdict (ISIC 2018 test):\n", pd.DataFrame(verdict).T.to_string(), "", "Reading: " + reading]
    for extra in ["full_ft.txt", "fruit_crop.txt"]:   # the all-label ceiling and the FruitNet background check
        if (OUT / extra).exists():
            L += ["", (OUT / extra).read_text()]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "features", "evaluate", "fusion", "ft", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "prepare":
        import e5_prepare_abnormality_sources as PR
        PR.main()
    elif a.step == "train":
        S1.train(B, *RUNS[a.task])
    elif a.step == "features":
        for t in TARGETS + ["isic_test"]:
            S4.extract_conditions(B, t, CONDS)
    elif a.step == "evaluate":
        for t in TARGETS:
            S4.evaluate_conditions(B, t, ["imagenet"] + CONDS)
        S4.external(B, ["imagenet"] + CONDS)
    elif a.step == "fusion":
        fusion(ABNORMAL[a.task])
    elif a.step == "ft":
        ft(a.task)
    else:
        summarize()
