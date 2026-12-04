"""A control that combines CLIP ViT-L and MONET as they come, without plant training.

The tests and decision rules were fixed before any run. Nothing is trained. The
two networks are combined exactly as in e7_combining_features.py, whose code this reuses, and compared with the
plant-trained pair saved there.
Steps (one SLURM job in longleaf/7_stronger_networks/clip_monet_combined/): evaluate, then summarize
-> pilot/out_s25/summary.txt (CPU)
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402
import e7_combining_features as S24    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s25"
S24.COMBOS["plain"] = lambda t: [("vitl_clip", "imagenet"), ("vitl_monet", "imagenet")]
NAMES = {("vitl_clip", "imagenet"): "CLIP ViT-L", ("vitl_monet", "imagenet"): "MONET",
         ("plain", "imagenet"): "CLIP + MONET as they come", ("combo", "big"): "CLIP + MONET, both + PlantVillage"}
COMPS = [(("combo", "big"), ("plain", "imagenet")),               # K1
         (("plain", "imagenet"), ("vitl_clip", "imagenet")),      # the generic benefit of combining
         (("combo", "big"), ("vitl_clip", "imagenet"))]


def _plain_job(t, r, splits, y, nc, ks):
    """Worker processes import e7_combining_features afresh, so the pair is registered there too."""
    S24.COMBOS["plain"] = lambda t: [("vitl_clip", "imagenet"), ("vitl_monet", "imagenet")]
    return S24._job("plain", 0, t, r, splits, y, nc, ks)


def evaluate():
    import e6_other_lesion_targets as G
    OUT.mkdir(parents=True, exist_ok=True)
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    data = {"ham": (y, 7, S1.make_splits(y, g, 7), list(S1.KS))}
    S1.KS = G.KS                                     # make_splits draws shots for the module's k values
    for t in ["pad_ufes20", "hiba_derm"]:
        tb = pd.read_csv(S4.OUT / "cache" / f"{t}_index.csv")
        nc = int(tb.y.max()) + 1
        data[t] = (tb.y.values, nc, S1.make_splits(tb.y.values, tb.group.values, nc), list(G.KS))
    from joblib import Parallel, delayed
    rs = S1.readouts("vitl_clip")
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_plain_job)(t, r, data[t][2], data[t][0], data[t][1], data[t][3]) for t in data for r in rs)
    res = {}
    for (_, _, t), rr in out:
        res.setdefault(t, {}).update(rr)
    for t, (yt, nc, splits, ks) in data.items():
        S = res[t]
        np.savez_compressed(OUT / f"plain_{t}.npz", **{
            f"{sp}|{k}": S[f"{max(rs, key=lambda r: S[f'{r}|{sp}|{k}|val_ba'].mean())}|{sp}|{k}|test_pred"]
            == yt[splits[sp]["te"]][None] for sp, k in itertools.product(S1.SPLITS, ks)})
    yh, _, splits_h, ks_h = data["ham"]
    chosen = {(sp, k): max(rs, key=lambda r: res["ham"][f"{r}|{sp}|{k}|val_ba"].mean())
              for sp in S1.SPLITS for k in ks_h}
    ye = S4.load_isic("isic_test")[0]["y"].values
    _, ext = S24._ext_job("plain", 0, chosen, splits_h, yh, ks_h)
    np.savez_compressed(OUT / "plain_isic_test.npz", **{key: v == ye[None] for key, v in ext.items()})


def summarize():
    import e6_other_lesion_targets as G
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    singles = [("vitl_clip", "imagenet"), ("vitl_monet", "imagenet")]

    def extra(t, ks):
        Z, W = np.load(S24.OUT / f"combo_{t}.npz"), np.load(OUT / f"plain_{t}.npz")
        out = {("combo", f"big_s{s}"): {(sp, k): Z[f"big|{s}|{sp}|{k}"] for sp in S1.SPLITS for k in ks}
               for s in S22.SEEDS}
        out["plain", "imagenet"] = {(sp, k): W[f"{sp}|{k}"] for sp in S1.SPLITS for k in ks}
        return out

    isic = {}
    for b, c in singles:
        E = np.load(S4.OUT / b / "isic_test" / f"ext_{c}.npz")
        isic[b, c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    tests = {"ISIC 2018 test": ({**isic, **extra("isic_test", S1.KS)}, S4._boot_ext(len(ye), ye, S22.SEEDS),
                                {sp: ye for sp in S1.SPLITS}, S1.KS),
             "HAM10000": ({**{x: S22.correct_ham(*x, yte) for x in singles}, **extra("ham", S1.KS)},
                          S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7,
                                   S22.SEEDS), yte, S1.KS)}
    for t in ["pad_ufes20", "hiba_derm"]:
        Z = np.load(P.ROOT / "pilot" / "out_s23" / f"correct_{t}.npz")
        yt = {sp: Z[f"y|{sp}"] for sp in S1.SPLITS}
        C = {(b, c): {(sp, k): Z[f"{b}|{c}|{sp}|{k}"] for sp in S1.SPLITS for k in G.KS} for b, c in singles}
        nc = int(max(v.max() for v in yt.values())) + 1
        tests[S24.LABEL[t]] = ({**C, **extra(t, G.KS)},
                               S4.BootS(yt, {sp: Z[f"g|{sp}"] for sp in S1.SPLITS}, nc, S22.SEEDS), yt, G.KS)
    nclass = lambda yt: int(max(v.max() for v in yt.values())) + 1
    levels = pd.DataFrame([dict(network=NAMES[x], test=test, ba=S22._ba(C, x, yt, nclass(yt), ks))
                           for test, (C, _, yt, ks) in tests.items() for x in NAMES])
    gains = pd.DataFrame([dict(comparison=f"{NAMES[a]} - {NAMES[b]}", test=test, **S22._cmp(Bx, C, a, b, ks))
                          for a, b in COMPS for test, (C, Bx, _, ks) in tests.items()])
    k1 = gains[(gains.comparison == f"{NAMES[COMPS[0][0]]} - {NAMES[COMPS[0][1]]}")
               & (gains.test == "ISIC 2018 test")].iloc[0]
    holds = bool(k1.lo > 0)
    reading = (f"Plant training adds to the best combination: +{k1.gain:.1f} points of its gain over CLIP as it comes."
               if holds else "The combination's gain is mostly the generic benefit of combining two strong networks.")
    OUT.mkdir(parents=True, exist_ok=True)
    levels.to_csv(OUT / "levels.csv", index=False)
    gains.to_csv(OUT / "gains.csv", index=False)
    gains["txt"] = [f"{x.gain:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}] {x.cells}" for x in gains.itertuples()]
    order = list(tests)
    L = ["Leaves to Lesions -- control: CLIP ViT-L + MONET combined as they come (no training; prediction fixed in "
         "pilot/7_stronger_networks/plan_clip_monet_combined.md before any run).", "",
         "Balanced accuracy (%), mean over k (ISIC and HAM10000 k = 5/20/50; PAD-UFES-20 and HIBA k = 5/20):\n",
         levels.pivot(index="network", columns="test", values="ba").reindex(list(NAMES.values()))[order].round(1)
         .to_string(), "",
         "Paired differences in points (95% CI, seed x split cells positive):\n",
         gains.pivot(index="comparison", columns="test", values="txt")
         .reindex([f"{NAMES[a]} - {NAMES[b]}" for a, b in COMPS])[order].to_string(), "",
         f"Pre-registered prediction K1 (ISIC 2018 test): plant-trained pair beats the pair as they come: {holds}", "",
         "Reading: " + reading]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["evaluate", "summarize"])
    {"evaluate": evaluate, "summarize": summarize}[ap.parse_args().step]()
