"""Can the harmful part of the PlantVillage network be hidden one feature direction at a time (stage 10)?

Keeping only what helps (stage 9, keep_what_helps.py) hid the harmful part of the PlantVillage-trained network
only coarsely, with whole layers and one global weight. The bad set halved but did not approach zero, and choosing
features from the shots (sparse L1) failed. Hiding what hurts goes direction by direction, and what to hide (the
null set) is decided on held-out data only.
  change      for one readout, delta(x) = f_source(x) - f_ImageNet(x). The two DINO ViT-S networks share coordinates
              (median per-coordinate correlation 0.86-0.92 on HAM10000), so delta is what source training changed.
  directions  the principal directions of delta over the split's training pool (images only, no labels).
  hiding      a set H of directions is hidden by putting ImageNet's value back along them,
              z = f_source - (delta U_H) U_H^T. Hiding nothing gives the source network, hiding all gives ImageNet.
  ranking     on half A of the validation split (halves by lesion), for every k and shot draw, fit the screen's
              classifier (stage 1, source_screen.py) on the source features. Then measure, without refitting, how
              half-A balanced accuracy changes when each single direction is hidden. A direction's score is that
              change averaged over all 60 fits. This gives one fixed ranking per network, split and readout, the
              candidate null set.
  choosing    hide the n best-scoring directions among those whose score is positive, n in {0, 2, 8, 32, 128}, and
              refit on the shots. n and the readout are chosen on half B. n = 0 is the source network itself.
  scoring     on the HAM10000 test lesions and the held-out ISIC 2018 test set. Gains use the bootstrap of the
              credibility checks (stage 4), and the bad set uses the measures of almost_surely.py. Baselines are
              the keep-what-helps predictions, which are identical to the screen's.
The tests are fixed before any result:
  (1) a gain over the source network alone on the ISIC test set, CI above zero
  (2) a smaller bad set (images hurt, runs worse by > 1 point) than the source alone and than the best
      keep-what-helps method (chosen-input fusion: 0.46% of ISIC images hurt, 3.5% of runs worse by > 1 point)
  (3) the gain stays specific to PlantVillage: PlantVillage minus Food-101 under the same procedure, CI above zero

Steps:
  evaluate --task i      every seed, split, readout and n for one source (CPU; i in 0-2)
  summarize              -> outputs/hide_what_hurts/summary.txt (CPU)
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import first_pilot as P            # noqa: E402
import source_screen as S1          # noqa: E402
import credibility_checks as S4          # noqa: E402
import keep_what_helps as S9          # noqa: E402
from common.heads import shot_scaling as _shot_scaling  # noqa: E402

OUT = P.ROOT / "outputs" / "hide_what_hurts"
B = S9.B
SOURCES10 = ["plant", "plant_disease2", "food"]
NS = [0, 2, 8, 32, 128]                     # directions hidden; 0 = the source network itself
CHANGED = ["b9", "b12", "cls", "cat"]       # b6 is identical in both networks (blocks 1-6 are frozen)


def val_halves(g_val, sp):
    """Positions in the validation split of half A (ranks the directions) and half B (chooses n and the readout),
    split by lesion."""
    groups = np.unique(g_val)
    a = set(np.random.RandomState(2000 + sp).permutation(groups)[:len(groups) // 2])
    m = np.array([x in a for x in g_val])
    return np.flatnonzero(m), np.flatnonzero(~m)


def _ba(pred, y):
    """Balanced accuracy over the classes present in y; pred is (images,) or (images, m) for m classifiers at once."""
    return np.mean([(pred[y == c] == c).mean(0) for c in np.unique(y)], 0)


def _fits(X, Xi, dims, y, split, ks, valB, out, key):
    """Fit the screen's classifier on the shots of every k and draw, and return the fitted classifiers.

    Half-B accuracy and the test and ISIC predictions go into out as key|k|valB, key|k|test_pred and key|k|isic_pred."""
    clfs = []
    for k in ks:
        accB, te, isic = [], [], []
        for idx in split["shots"][k]:
            mu, sd, scale = _stats(X, idx, dims)
            clf = S9._fit((X[idx] - mu) / sd * scale, y[idx])
            clfs.append((clf, mu, sd, scale))
            accB.append(_ba(clf.predict((X[valB] - mu) / sd * scale), y[valB]))
            te.append(clf.predict((X[split["te"]] - mu) / sd * scale).astype(np.int8))
            isic.append(clf.predict((Xi - mu) / sd * scale).astype(np.int8))
        out[f"{key}|{k}|valB"] = np.array(accB)
        out[f"{key}|{k}|test_pred"] = np.stack(te)
        out[f"{key}|{k}|isic_pred"] = np.stack(isic)
    return clfs


def _job(paths_in, paths_src, sp, split, vA, vB, y, ks, ns):
    """One source network and one split, every readout and every n.

    Runs in a worker process, so everything it needs is passed in."""
    import warnings
    warnings.filterwarnings("ignore")
    (Hin, Iin), (Hsrc, Isrc) = [(np.load(h), np.load(i)) for h, i in (paths_in, paths_src)]
    valA, valB = split["val"][vA], split["val"][vB]
    out = {}
    for r in ["b6"] + CHANGED:
        (X, dims), (Xi, _) = S1.readout(Hsrc, r, B), S1.readout(Isrc, r, B)
        clfs = _fits(X, Xi, dims, y, split, ks, valB, out, f"{r}|0|{sp}")
        if r == "b6":
            continue
        D, Di = X - S1.readout(Hin, r, B)[0], Xi - S1.readout(Iin, r, B)[0]
        tr = split["itr"]
        _, s, vt = np.linalg.svd(D[tr] - D[tr].mean(0), full_matrices=False)
        keep = s > 1e-6 * s[0]
        U, var = vt[keep].T, s[keep] ** 2 / (s[keep] ** 2).sum()
        Ph, Pi = D @ U, Di @ U                          # each image's change along each direction
        # score each direction on half A by the change in balanced accuracy when it alone is hidden (no refit)
        Xa, Pa, ya = X[valA], Ph[valA], y[valA]
        score = np.zeros(U.shape[1])
        for clf, mu, sd, scale in clfs:
            dec = ((Xa - mu) / sd * scale) @ clf.coef_.T + clf.intercept_
            G = (U * (scale / sd)[:, None]).T @ clf.coef_.T     # decision change per unit of change along each
            score += _ba(np.argmax(dec[:, None, :] - Pa[:, :, None] * G[None], axis=2), ya) - _ba(dec.argmax(1), ya)
        score /= len(clfs)
        out[f"{r}|{sp}|score"], out[f"{r}|{sp}|var"] = score, var
        order = [j for j in np.argsort(-score) if score[j] > 0]
        done = {0: f"{r}|0|{sp}"}
        for n in ns[1:]:
            m, key = min(n, len(order)), f"{r}|{n}|{sp}"
            H = order[:m]
            out[f"{key}|hidden"] = np.array([m, var[H].sum()])
            if m in done:                                # the same set as a smaller n
                for k, x in itertools.product(ks, ["valB", "test_pred", "isic_pred"]):
                    out[f"{key}|{k}|{x}"] = out[f"{done[m]}|{k}|{x}"]
                continue
            _fits(X - Ph[:, H] @ U[:, H].T, Xi - Pi[:, H] @ U[:, H].T, dims, y, split, ks, valB, out, key)
            done[m] = key
    return out


def evaluate(s):
    from joblib import delayed
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    paths = lambda c: (S9.feats_path("ham", c), S9.feats_path("isic_test", c))
    fn = lambda t: OUT / "preds" / f"null_{s}_s{t}.npz"
    todo = [t for t in S9.SEEDS if not fn(t).exists()]
    jobs = [(t, delayed(_job)(paths("imagenet"), paths(f"{s}_s{t}"), sp, splits[sp],
                              *val_halves(g[splits[sp]["val"]], sp), y, S1.KS, NS))
            for t in todo for sp in S1.SPLITS]
    print(f"{s}: seeds {todo}", flush=True)
    S9._run(jobs, {t: len(S1.SPLITS) for t in todo}, fn)


# ---------------------------------------------------------------- summary
METHODS = {"source alone": "source alone", "stage 9: chosen input": "fusion: chosen input",
           "null set": "null set", "nothing hidden (chosen on half B)": "nothing hidden"}


def summarize():
    import almost_surely as A
    import bad_set as BS
    tab, _ = S1.load_target("ham")
    y, g = tab["y"].values, tab["group"].values
    splits = S1.make_splits(y, g, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ham_labels = np.concatenate([yte[sp] for sp in S1.SPLITS])
    Bh = S4.BootS(yte, {sp: pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS}, 7, S9.SEEDS)
    ye = S4.load_isic("isic_test")[0]["y"].values
    Be = S4._boot_ext(len(ye), ye, S9.SEEDS)
    cands = [("b6", 0)] + [(r, n) for r in CHANGED for n in NS]
    corr, rows, runs, imgs, picks, same = {}, [], [], [], [], []
    for s in SOURCES10:
        ham, isic = BS.correctness(s, yte, ye)       # ImageNet-only and the keep-what-helps methods, as S9 picks them
        for name in list(ham):
            if name != "imagenet" and name.rsplit("_s", 1)[0] not in METHODS.values():
                del ham[name], isic[name]
        N = {t: np.load(OUT / "preds" / f"null_{s}_s{t}.npz") for t in S9.SEEDS}
        S_src = {t: np.load(S9.OUT / "preds" / f"single_{s}_s{t}.npz") for t in S9.SEEDS}
        for t, sp, k in itertools.product(S9.SEEDS, S1.SPLITS, S1.KS):
            accB = lambda c: N[t][f"{c[0]}|{c[1]}|{sp}|{k}|valB"].mean()
            for m, (r, n) in [("null set", max(cands, key=accB)),
                              ("nothing hidden", max([c for c in cands if c[1] == 0], key=accB))]:
                key = f"{r}|{n}|{sp}|{k}"
                ham.setdefault(f"{m}_s{t}", {})[sp, k] = N[t][f"{key}|test_pred"] == yte[sp][None]
                isic.setdefault(f"{m}_s{t}", {})[sp, k] = N[t][f"{key}|isic_pred"] == ye[None]
                if m == "null set":
                    hid = N[t][f"{r}|{n}|{sp}|hidden"] if n else np.zeros(2)
                    picks.append(dict(source=s, seed=t, split=sp, k=k, readout=r, n=n, hidden=hid[0],
                                      var_hidden=hid[1]))
            for r in CHANGED:          # hiding nothing must reproduce the stored source-alone predictions
                same.append((N[t][f"{r}|0|{sp}|{k}|test_pred"] == S_src[t][f"{r}|{sp}|{k}|test_pred"]).mean())
        for t, sp, r in itertools.product(S9.SEEDS, S1.SPLITS, CHANGED):
            sc = N[t][f"{r}|{sp}|score"]
            picks.append(dict(source=s, seed=t, split=sp, readout=r, positive=(sc > 0).mean(), directions=len(sc)))
        corr[s] = ham, isic
        for label, name in METHODS.items():
            for test, C, ylab, labels in [("HAM10000", ham, yte, ham_labels), ("ISIC 2018 test", isic, ye, ye)]:
                row, _ = A.run_level(C, ylab, name)
                runs.append(dict(row, test=test, source=s, method=label))
                D, a, b = A.per_image(C, name, ham=test == "HAM10000")
                imgs += [dict(x, source=s, method=label) for x in A.image_level(D, a, b, labels, name, test)[0]]
        print("summarized", s, flush=True)

    acc = lambda s, name, test, t, sp, k: corr[s][test == "ISIC 2018 test"][f"{name}_s{t}" if name != "imagenet"
                                                                            else name][sp, k].mean(0)
    contrasts = [(s, label, ref) for s in SOURCES10 for label in METHODS for ref in ["imagenet", "source alone"]
                 if label != ref] + [(s, "null set", ref) for s in SOURCES10
                                     for ref in ["stage 9: chosen input", "nothing hidden (chosen on half B)"]]
    contrasts = [c for c in contrasts if not (c[1] == "source alone" and c[2] == "source alone")]
    for (s, label, ref), (test, Bx) in itertools.product(contrasts, [("HAM10000", Bh), ("ISIC 2018 test", Be)]):
        refname = "imagenet" if ref == "imagenet" else METHODS[ref]
        gg, lo, hi, cells = Bx.gain(lambda t, sp: np.mean([acc(s, METHODS[label], test, t, sp, k)
                                                          - acc(s, refname, test, t, sp, k) for k in S1.KS], 0))
        rows.append(dict(comparison=f"{label} - {ref}", source=s, test=test, gain=100 * gg, lo=100 * lo,
                         hi=100 * hi, cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    for s, label, (test, Bx) in itertools.product([s for s in SOURCES10 if s != "food"], ["source alone", "null set"],
                                                  [("HAM10000", Bh), ("ISIC 2018 test", Be)]):
        name = METHODS[label]
        gg, lo, hi, cells = Bx.gain(lambda t, sp: np.mean([acc(s, name, test, t, sp, k)
                                                          - acc("food", name, test, t, sp, k) for k in S1.KS], 0))
        rows.append(dict(comparison=f"{label}: source - Food-101", source=s, test=test, gain=100 * gg, lo=100 * lo,
                         hi=100 * hi, cells_pos=f"{sum(x > 0 for x in cells)}/{len(cells)}"))

    OUT.mkdir(parents=True, exist_ok=True)
    G, R, I, K = pd.DataFrame(rows), pd.DataFrame(runs), pd.DataFrame(imgs), pd.DataFrame(picks)
    for name, df in [("gains", G), ("bad_set_runs", R), ("bad_set_images", I), ("choices", K)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    G = G.assign(txt=[f"{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] {r.cells_pos}" for r in G.itertuples()])
    T = R.merge(I, on=["test", "source", "method"])
    pct = lambda x: f"{100 * x:.1f}%"
    T = T.assign(**{"gain": T.mean_gain.round(2),
                    "P(better)": [f"{pct(r.p_better)} [{pct(r.p_lo)}, {pct(r.p_hi)}]" for r in T.itertuples()],
                    "P(worse by >1 pt)": T.p_worse_by_1pt.map(pct),
                    "hurt (chance)": [f"{r.hurt_both:.2f}% ({r.hurt_expected:.2f}%)" for r in T.itertuples()],
                    "helped (chance)": [f"{r.helped_both:.2f}% ({r.helped_expected:.2f}%)" for r in T.itertuples()]})
    order = [(s, m) for s in SOURCES10 for m in METHODS]
    L = [f"Leaves to Lesions -- stage 10: hide what hurts, one direction at a time (DINO ViT-S; seeds {S9.SEEDS}; "
         "directions ranked on half A of the validation split, n and the readout chosen on half B).",
         f"Check: hiding nothing reproduces stage 9's source-network predictions for {100 * np.mean(same):.2f}% of "
         "test images.", "",
         "Gains (balanced-accuracy points, mean over k, 95% CI, cells positive):\n",
         G.pivot_table(index=["comparison", "source"], columns="test", values="txt", aggfunc="first").to_string(),
         "", "The bad set (runs paired with the ImageNet-only run on the same shots; hurt / helped = % of test images "
         f"moved >= {int(100 * A.TAU)} points in both halves; chance = the rate if the halves were independent):", ""]
    for test in ["ISIC 2018 test", "HAM10000"]:
        L += [f"{test}:\n", T[T.test == test].set_index(["source", "method"])[
            ["gain", "P(better)", "P(worse by >1 pt)", "hurt (chance)", "helped (chance)"]].reindex(order).to_string(),
            ""]
    ch = K[K.n.notna()]
    sc = K[K.positive.notna()]
    L += ["What half B chose for the null set (share of seed x split x k cells, %):\n",
          (pd.crosstab(ch.source, ch.n.astype(int), normalize="index") * 100).round(0).to_string(), "",
          (pd.crosstab(ch.source, ch.readout, normalize="index") * 100).round(0).to_string(), "",
          "When something is hidden: directions hidden and share of the change's variance they carry (means):\n",
          ch[ch.n > 0].groupby("source")[["hidden", "var_hidden"]].mean().round(3).to_string(), "",
          "Share of directions scoring positive on half A (hiding them alone raises accuracy), mean:\n",
          sc.groupby(["source", "readout"]).positive.mean().unstack().round(2).to_string()]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


# ---------------------------------------------------------------- shared code (common/), with this module's settings
# These call common/ with this module's settings, read at call time (scripts reassign some of them).
def _stats(X, idx, dims):
    """The screen's standardisation on the shots, as in second_pilot.fit_predict."""
    return _shot_scaling(X[idx], dims)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["evaluate", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "evaluate":
        evaluate(SOURCES10[a.task])
    else:
        summarize()
