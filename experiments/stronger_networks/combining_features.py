"""Combines the features of several networks, to test whether different sources complement each other.

The tests and decision rules were fixed before any run. Nothing is trained.
Existing networks' features are placed side by side and classified as single networks are:
  mix     DINO ViT-S trained on PlantVillage healthy vs diseased, on cropped VisA and on painted blotches (same seed)
  plant3  three DINO ViT-S PlantVillage networks (seeds t, t+1, t+2), the control
  big     CLIP ViT-L and MONET, both after PlantVillage (same seed)
Steps:
  evaluate   correctness of every combination on HAM10000, ISIC 2018 test, PAD-UFES-20 and HIBA (CPU)
  summarize  -> outputs/combining_features/summary.txt (CPU)
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P        # noqa: E402
import second_pilot as Q       # noqa: E402
import source_screen as S1      # noqa: E402
import credibility_checks as S4      # noqa: E402
import stronger_networks as S22    # noqa: E402

OUT = P.ROOT / "outputs" / "combining_features"
SEEDS = S22.SEEDS
COMBOS = {"mix": lambda t: [("vits_dino", f"plant_disease2_s{t}"), ("vits_dino", f"visa_defect_crop_s{t}"),
                            ("vits_dino", f"coil_blotch_s{t}")],
          "plant3": lambda t: [("vits_dino", f"plant_disease2_s{(t + i) % 6}") for i in range(3)],
          "big": lambda t: [("vitl_clip", f"plant_s{t}"), ("vitl_monet", f"plant_s{t}")]}
NAMES = {("vits_dino", "imagenet"): "DINO ViT-S", ("vits_dino", "plant_disease2"): "DINO ViT-S + PlantVillage",
         ("combo", "plant3"): "Three PlantVillage ViT-S (control)",
         ("combo", "mix"): "PlantVillage + defects + blotches ViT-S",
         ("vitl_clip", "imagenet"): "CLIP ViT-L", ("vitl_clip", "plant"): "CLIP ViT-L + PlantVillage",
         ("vitl_monet", "plant"): "MONET + PlantVillage", ("combo", "big"): "CLIP + MONET, both + PlantVillage"}
COMPS = [(("combo", "mix"), ("vits_dino", "plant_disease2")),        # M1
         (("combo", "mix"), ("combo", "plant3")),                     # M2
         (("combo", "big"), ("vitl_clip", "plant")),                  # M3
         (("combo", "plant3"), ("vits_dino", "plant_disease2")),     # the generic benefit of combining
         (("combo", "mix"), ("vits_dino", "imagenet")),
         (("combo", "big"), ("vitl_monet", "plant")),
         (("combo", "big"), ("vitl_clip", "imagenet"))]
LABEL = {"ham": "HAM10000", "isic_test": "ISIC 2018 test", "pad_ufes20": "PAD-UFES-20", "hiba_derm": "HIBA"}


def path(b, c, t):
    return (S1.OUT if t == "ham" else S4.OUT) / b / t / f"feats_{c}.npz"


def stack(nets, t, r):
    """The networks' readout r side by side, with every block's width so that each block gets equal weight."""
    X, dims = [], []
    for b, c in nets:
        x, d = S1.readout(np.load(path(b, c, t)), r, b)
        X.append(x)
        dims += d or [x.shape[1]]
    return np.hstack(X), dims


def _job(name, seed, t, r, splits, y, nc, ks):
    """As source_screen._eval_job, for a combination of networks."""
    import warnings
    warnings.filterwarnings("ignore")
    X, dims = stack(COMBOS[name](seed), t, r)
    res = {}
    for sp, split in splits.items():
        for k in ks:
            val_ba, test_pred = [], []
            for idx in split["shots"][k]:
                pv, pt = Q.fit_predict(X, y, idx, [split["val"], split["te"]], dims)
                val_ba.append(Q.balanced_acc(pv, y[split["val"]], nc))
                test_pred.append(pt.astype(np.int8))
            res[f"{r}|{sp}|{k}|val_ba"] = np.array(val_ba)
            res[f"{r}|{sp}|{k}|test_pred"] = np.stack(test_pred)
    return (name, seed, t), res


def _ext_job(name, seed, chosen, splits, y, ks):
    """As credibility_checks._ext_job. Fits on the HAM10000 shots at the readout chosen on HAM10000 validation and
    predicts ISIC."""
    import warnings
    warnings.filterwarnings("ignore")
    cache, res = {}, {}
    for sp, split in splits.items():
        for k in ks:
            r = chosen[sp, k]
            if r not in cache:
                cache[r] = (stack(COMBOS[name](seed), "ham", r), stack(COMBOS[name](seed), "isic_test", r))
            (Xh, dims), (Xe, _) = cache[r]
            res[f"{sp}|{k}"] = np.stack([S4._fit_predict_ext(Xh[idx], y[idx], Xe, dims) for idx in split["shots"][k]])
    return (name, seed), res


def evaluate():
    from joblib import Parallel, delayed
    import other_lesion_targets as G
    OUT.mkdir(parents=True, exist_ok=True)
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    data = {"ham": (y, 7, S1.make_splits(y, g, 7), list(S1.KS))}
    S1.KS = G.KS                                     # make_splits draws shots for the module's k values
    for t in ["pad_ufes20", "hiba_derm"]:
        tb = pd.read_csv(S4.OUT / "cache" / f"{t}_index.csv")
        nc = int(tb.y.max()) + 1
        data[t] = (tb.y.values, nc, S1.make_splits(tb.y.values, tb.group.values, nc), list(G.KS))
    rs = lambda n: S1.readouts(COMBOS[n](0)[0][0])
    jobs = [(n, s, t, r) for n in COMBOS for s in SEEDS for t in data for r in rs(n)]
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_job)(n, s, t, r, data[t][2], data[t][0], data[t][1], data[t][3]) for n, s, t, r in jobs)
    res = {}
    for key, rr in out:
        res.setdefault(key, {}).update(rr)
    for t, (yt, nc, splits, ks) in data.items():
        arr = {}
        for n, s in itertools.product(COMBOS, SEEDS):
            S = res[n, s, t]
            for sp, k in itertools.product(S1.SPLITS, ks):
                r = max(rs(n), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
                arr[f"{n}|{s}|{sp}|{k}"] = S[f"{r}|{sp}|{k}|test_pred"] == yt[splits[sp]["te"]][None]
        np.savez_compressed(OUT / f"combo_{t}.npz", **arr)
    yh, _, splits_h, ks_h = data["ham"]
    chosen = {(n, s): {(sp, k): max(rs(n), key=lambda r: res[n, s, "ham"][f"{r}|{sp}|{k}|val_ba"].mean())
                       for sp in S1.SPLITS for k in ks_h} for n in COMBOS for s in SEEDS}
    ext = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_ext_job)(n, s, chosen[n, s], splits_h, yh, ks_h) for n in COMBOS for s in SEEDS)
    ye = S4.load_isic("isic_test")[0]["y"].values
    np.savez_compressed(OUT / "combo_isic_test.npz",
                        **{f"{n}|{s}|{key}": v == ye[None] for (n, s), rr in ext for key, v in rr.items()})


def summarize():
    import other_lesion_targets as G
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    singles = [x for x in NAMES if x[0] != "combo"]
    conds = lambda x: [x[1]] if x[1] == "imagenet" else [f"{x[1]}_s{s}" for s in SEEDS]

    def combos(t, ks):
        Z = np.load(OUT / f"combo_{t}.npz")
        return {("combo", f"{n}_s{s}"): {(sp, k): Z[f"{n}|{s}|{sp}|{k}"] for sp in S1.SPLITS for k in ks}
                for n in COMBOS for s in SEEDS}

    ham = {(b, c): S22.correct_ham(b, c, yte) for b, f in singles for c in conds((b, f))}
    isic = {}
    for b, f in singles:
        for c in conds((b, f)):
            E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
            isic[b, c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"ISIC 2018 test": ({**isic, **combos("isic_test", S1.KS)}, S4._boot_ext(len(ye), ye, SEEDS),
                                {sp: ye for sp in S1.SPLITS}, S1.KS),
             "HAM10000": ({**ham, **combos("ham", S1.KS)},
                          S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7, SEEDS),
                          yte, S1.KS)}
    for t in ["pad_ufes20", "hiba_derm"]:              # the singles' correctness from the strongest-network test
        Z = np.load(P.ROOT / "outputs" / "clip_monet_plants" / f"correct_{t}.npz")
        yt = {sp: Z[f"y|{sp}"] for sp in S1.SPLITS}
        C = {(b, c): {(sp, k): Z[f"{b}|{c}|{sp}|{k}"] for sp in S1.SPLITS for k in G.KS}
             for b, f in singles for c in conds((b, f))}
        nc = int(max(v.max() for v in yt.values())) + 1
        tests[LABEL[t]] = ({**C, **combos(t, G.KS)}, S4.BootS(yt, {sp: Z[f"g|{sp}"] for sp in S1.SPLITS}, nc, SEEDS),
                           yt, G.KS)
    nclass = lambda yt: int(max(v.max() for v in yt.values())) + 1
    levels = pd.DataFrame([dict(network=NAMES[x], test=test, ba=S22._ba(C, x, yt, nclass(yt), ks))
                           for test, (C, _, yt, ks) in tests.items() for x in NAMES])
    gains = pd.DataFrame([dict(comparison=f"{NAMES[a]} - {NAMES[b]}", test=test, **S22._cmp(Bx, C, a, b, ks))
                          for a, b in COMPS for test, (C, Bx, _, ks) in tests.items()])
    get = lambda a, b: gains[(gains.comparison == f"{NAMES[a]} - {NAMES[b]}") & (gains.test == "ISIC 2018 test")].iloc[0]
    m = [bool(get(*c).lo > 0) for c in COMPS[:3]]
    rules = pd.DataFrame([dict(rule="M1", test="mix beats the single PlantVillage network", holds=m[0]),
                          dict(rule="M2", test="mix beats three PlantVillage networks", holds=m[1]),
                          dict(rule="M3", test="CLIP + MONET (both + PlantVillage) beats CLIP + PlantVillage", holds=m[2])])
    reading = ("The sources are complementary: combining what each teaches beats more of the same." if m[0] and m[1]
               else "Combining helps, but no more than combining three plant networks: the generic benefit of several "
               "networks." if m[0] else "Combining the sources does not beat plants alone.")
    big = levels[(levels.network == NAMES["combo", "big"]) & (levels.test == "ISIC 2018 test")].ba.iloc[0]
    reading += (f" The combined large pair is the best practical result ({big:.1f}% on ISIC)." if m[2] else
                " The combined large pair does not clearly beat CLIP ViT-L + PlantVillage alone.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("levels", levels), ("gains", gains), ("verdict", rules)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    gains["txt"] = [f"{x.gain:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}] {x.cells}" for x in gains.itertuples()]
    order = list(tests)
    L = ["Leaves to Lesions -- combining features from different sources (no training; tests fixed in "
         "a written plan before any run).", "",
         "Balanced accuracy (%), mean over k (ISIC and HAM10000 k = 5/20/50; PAD-UFES-20 and HIBA k = 5/20):\n",
         levels.pivot(index="network", columns="test", values="ba").reindex(list(NAMES.values()))[order].round(1)
         .to_string(), "",
         "Paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS])[order].to_string(), "",
         "Pre-registered predictions (ISIC 2018 test):\n", rules.set_index("rule").to_string(), "",
         "Reading: " + reading]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["evaluate", "summarize"])
    {"evaluate": evaluate, "summarize": summarize}[ap.parse_args().step]()
