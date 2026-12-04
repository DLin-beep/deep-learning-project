"""Does a bigger abnormality source transfer better (stage 13)?

The tests and decision rules were fixed before any run. The source is PlantVillage
healthy vs diseased (natural class mix) at 1,350 to 43,200 images, nested within seed. Each size is trained for the
10 epochs of e1_screen.py (arm E: plant_n<size>) or for 840 steps whatever the size (arm S: plant_n<size>_840steps).
plant_n5400 is in both arms. DINO ViT-S, 6 seeds, tested on HAM10000 and the held-out ISIC 2018 test set.
Steps (SLURM jobs in longleaf/5_good_sources/source_size/):
  check                  the samplers: sizes, nesting, the held-out set, class mix, step budgets (CPU)
  train --task i         one variant x seed, longest runs first (GPU; i in 0-65)
  features               HAM10000 and ISIC 2018 test features (GPU)
  evaluate               few-shot predictions on HAM10000, external predictions on ISIC (CPU)
  summarize              -> pilot/out_s13/summary.txt (CPU)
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

OUT = P.ROOT / "pilot" / "out_s13"
B = "vits_dino"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
NEW = S1.SIZE_SOURCES
ARM_E = [f"plant_n{n}" for n in S1.SIZE_N]
ARM_S = [f"plant_n{n}_840steps" if n != 5400 else "plant_n5400" for n in S1.SIZE_N]
REF = "plant_disease2"                     # 5,400 images, the 38 classes sampled equally (e5_abnormality_sources.py)
LEARNT = 0.75


def steps(s):
    return S1.fixed_steps(s) or S1.EPOCHS * (S1.size_n(s) // S1.BATCH)


RUNS = [(s, t) for s in sorted(NEW, key=lambda s: -steps(s)) for t in SEEDS]
CONDS = [f"{s}_s{t}" for s, t in RUNS]


def check():
    """Fails before any GPU time if a sampler is wrong."""
    pool, held = S1._plantvillage_binary()
    hp = {f for f, _ in held}
    assert len(held) == 1000 and not hp & {f for f, _ in pool} and len(pool) >= max(S1.SIZE_N)
    natural = 1 - np.mean([y for _, y in pool])
    rows = []
    for t in [0, 3]:
        order = S1.source_items("plant_n43200", random.Random(t))[0]
        for s in NEW:
            items, classes = S1.source_items(s, random.Random(t))
            n = S1.size_n(s)
            assert classes == ["healthy", "diseased"] and items == order[:n], f"{s}: not the first {n} of the order"
            assert len({f for f, _ in items}) == n and not hp & {f for f, _ in items}, s
            share = 1 - np.mean([y for _, y in items])
            assert abs(share - natural) < 0.05, f"{s}: healthy share {share:.3f}"
            if t == 0:
                rows.append(dict(source=s, images=n, healthy_share=round(share, 3), steps=steps(s),
                                 epochs=round(steps(s) / (n // S1.BATCH), 2)))
    assert S1.source_items("plant_n5400", random.Random(1))[0] != S1.source_items("plant_n5400", random.Random(0))[0]
    assert S1.heldout_items("plant_n1350") == held and all(steps(s) == 840 for s in ARM_S)
    assert [steps(s) for s in ARM_E] == [10 * (n // 64) for n in S1.SIZE_N]
    print(f"PlantVillage: {len(pool)} images to draw from (healthy {natural:.3f}), {len(held)} held out")
    print(pd.DataFrame(rows).to_string(index=False))
    print("training order:", [s for s, t in RUNS[::len(SEEDS)]])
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
    conds = ["imagenet"] + [S11._name(f, t) for f in NEW + [REF] for t in SEEDS]
    ham = S11._correct("ham", conds, yte)
    isic = {}
    for c in conds:
        E = np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz")
        isic[c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"HAM10000": (ham, yte, ham_labels, Bh), "ISIC 2018 test": (isic, ye, ye, Be)}

    # learnt? (the fixed held-out PlantVillage set)
    learn = pd.DataFrame([dict(source=f, seed=t, heldout_ba=json.load(open(S1.OUT / B / "ckpt" / f"{f}_s{t}.json"))
                               .get("heldout_ba")) for f in NEW for t in SEEDS])
    learn["heldout_ba"] = learn.heldout_ba.astype(float)
    learnt = learn.groupby("source").heldout_ba.mean()
    ok = lambda *fs: all(learnt.get(f, np.nan) >= LEARNT for f in fs)

    # gains, the decisive contrasts, and points per doubling (least-squares slope over log2 size)
    comps = [(f, "imagenet") for f in NEW + [REF]] + [
        ("plant_n43200", "plant_n5400"), ("plant_n5400", "plant_n1350"), ("plant_n43200_840steps", "plant_n5400"),
        ("plant_n43200", "plant_n43200_840steps"), ("plant_n5400", REF)]
    G = [dict(comparison=f"{a} - {b}", test=test, **S11._gain(Bx, C, a, b, S1.KS))
         for a, b in comps for test, (C, _, _, Bx) in tests.items()]
    x = np.log2(np.array(S1.SIZE_N) / S1.SIZE_N[0])
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    for arm, fams in [("E (10 epochs)", ARM_E), ("S (840 steps)", ARM_S)]:
        for test, (C, _, _, Bx) in tests.items():
            gg, lo, hi, cells = Bx.gain(lambda t, sp: np.mean([sum(wi * C[f"{f}_s{t}"][sp, k].mean(0)
                                                                   for wi, f in zip(w, fams)) for k in S1.KS], 0))
            G.append(dict(comparison=f"points per doubling, arm {arm}", test=test, gain=100 * gg, lo=100 * lo,
                          hi=100 * hi, cells=f"{sum(c > 0 for c in cells)}/{len(cells)}"))
    G = pd.DataFrame(G)
    get = lambda c, test="ISIC 2018 test": G[(G.comparison == c) & (G.test == test)].iloc[0]
    beats = lambda c: bool(get(c).lo > 0)
    curve = pd.DataFrame([{"images": n, **{f"{test}, arm {arm}": S11._txt(get(f"{f} - imagenet", test))
                                           for arm, f in [("E", e), ("S", s)] for test in tests}}
                          for n, e, s in zip(S1.SIZE_N, ARM_E, ARM_S)]).set_index("images")
    mono = {arm: bool(np.all(np.diff([get(f"{f} - imagenet").gain for f in fams]) >= 0))
            for arm, fams in [("E", ARM_E), ("S", ARM_S)]}

    # the bad set, for every size against ImageNet-only
    runs, imgs, cls = [], [], []
    for f, (test, (C, ylab, labels, _)) in itertools.product(NEW, tests.items()):
        row, img, c = S11._bad_set(C, ylab, labels, f, test)
        runs.append(dict(row, test=test, source=f)); imgs.append(dict(img, source=f))
        cls += [dict(x, source=f) for x in c]
    R, I, K = pd.DataFrame(runs), pd.DataFrame(imgs), pd.DataFrame(cls)
    worse = K[K.hi < 0].groupby("source").cls.apply(lambda s: ", ".join(sorted(set(s))))

    # the pre-registered verdict
    rules = [("Z1", "plant_n43200 beats plant_n5400 (10 epochs each)", ["plant_n43200", "plant_n5400"],
              beats("plant_n43200 - plant_n5400")),
             ("Z2", "plant_n5400 beats plant_n1350 (10 epochs each)", ["plant_n5400", "plant_n1350"],
              beats("plant_n5400 - plant_n1350")),
             ("Z3", "plant_n43200_840steps beats plant_n5400 (840 steps each)", ["plant_n43200_840steps",
                                                                                "plant_n5400"],
              beats("plant_n43200_840steps - plant_n5400"))]
    verdict = pd.DataFrame([dict(rule=r, test=t, learnt=ok(*n), ci_above_zero=bool(h), holds=ok(*n) and bool(h))
                            for r, t, n, h in rules]).set_index("rule")
    holds = verdict.holds
    unlearnt = lambda *fs: "Not readable: " + ", ".join(f for f in fs if not ok(f)) + \
        f" not learnt (held-out balanced accuracy < {LEARNT})."
    if not ok("plant_n43200", "plant_n5400", "plant_n1350"):
        reading_size = unlearnt("plant_n43200", "plant_n5400", "plant_n1350")
    else:
        reading_size = {(True, True): "The gain keeps rising with source size: a bigger abnormality source is a "
                                      "better source.",
                        (False, True): "The gain saturates by about 5,400 images: more of the same data does not help.",
                        (False, False): "The gain is flat from 1,350 to 43,200 images: the amount of data is not the "
                                        "lever.",
                        (True, False): "Unexpected: no rise at small sizes but a rise at large ones; check "
                                       "learnability at small sizes."}[holds["Z1"], holds["Z2"]]
        if get("plant_n43200 - plant_n5400").hi < 0:
            reading_size += " More source training hurts: plant_n43200 is worse than plant_n5400."
    if not ok("plant_n43200", "plant_n43200_840steps", "plant_n5400"):
        reading_budget = unlearnt("plant_n43200", "plant_n43200_840steps", "plant_n5400")
    else:
        reading_budget = {(True, True): "More distinct images help at the same compute.",
                          (True, False): "The gain needs the longer training that a bigger set brings.",
                          (False, True): "More images help only without longer training: long source training "
                                         "over-specialises.",
                          (False, False): "Neither more images nor more training help."}[holds["Z1"], holds["Z3"]]

    # write
    for name, df in [("learnability", learn), ("gains", G), ("curve", curve.reset_index()), ("bad_set_runs", R),
                     ("bad_set_images", I), ("bad_set_classes", K), ("verdict", verdict.reset_index())]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    pct = lambda x: f"{100 * x:.1f}%"
    T = R.merge(I, on=["test", "source"])
    T = T.assign(**{"P(better)": [f"{pct(r.p_better)} [{pct(r.p_lo)}, {pct(r.p_hi)}]" for r in T.itertuples()],
                    "worse by >1 pt": T.p_worse_by_1pt.map(pct),
                    "hurt": [f"{r.hurt_both:.2f}% ({r.hurt_expected:.2f}%)" for r in T.itertuples()],
                    "helped": [f"{r.helped_both:.2f}% ({r.helped_expected:.2f}%)" for r in T.itertuples()]})
    order = ARM_E + [s for s in ARM_S if s not in ARM_E]
    L = [f"Leaves to Lesions -- stage 13: does a bigger abnormality source transfer better? (DINO ViT-S; seeds "
         f"{SEEDS}; PlantVillage healthy vs diseased, natural class mix; tests fixed in pilot/5_good_sources/plan_source_size.md before "
         "any run).", "",
         f"Was each source task learnt? Balanced accuracy on 1,000 held-out PlantVillage images (needs >= {LEARNT}):\n",
         learn.pivot(index="source", columns="seed", values="heldout_ba").reindex(order).assign(mean=learnt)
         .round(3).to_string(), "",
         "Gain over ImageNet-only by source size (balanced-accuracy points, mean over k = 5/20/50, 95% CI, seed x "
         "split cells positive); arm E trains 10 epochs, arm S 840 steps:\n", curve.to_string(), "",
         "Contrasts and slopes:\n",
         G[~G.comparison.str.endswith(" - imagenet") | (G.comparison == f"{REF} - imagenet")]
         .assign(txt=lambda d: [S11._txt(r) for _, r in d.iterrows()])
         .pivot(index="comparison", columns="test", values="txt").to_string(), "",
         f"Monotone in point estimates (ISIC): arm E {mono['E']}, arm S {mono['S']}.", "",
         "The bad set, each size against ImageNet-only on the same shots (hurt / helped = % of test images moved >= 10 "
         "points in both halves; chance in brackets):\n"]
    for test in tests:
        L += [f"{test}:", T[T.test == test].set_index("source").reindex(order)[
            ["mean_gain", "P(better)", "worse by >1 pt", "hurt", "helped"]].round(2).to_string(), ""]
    Ki = K[K.test == "ISIC 2018 test"]
    L += ["Change per lesion class on the ISIC test set (points, 95% CI over seeds and images):\n",
          Ki.assign(txt=[f"{r.change:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]" for r in Ki.itertuples()])
          .pivot(index="source", columns="cls", values="txt").reindex(order).to_string(), "",
          "Classes worse with 95% confidence on either test set: "
          + ("; ".join(f"{f}: {w}" for f, w in worse.items()) if len(worse) else "none"), "",
          "Pre-registered verdict (ISIC 2018 test; 'holds' needs the variants learnt and the paired CI above zero):\n",
          verdict.to_string(), "",
          "Reading Z1 / Z2 (source size, 10 epochs): " + reading_size,
          "Reading Z1 / Z3 (data or training length): " + reading_budget]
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
