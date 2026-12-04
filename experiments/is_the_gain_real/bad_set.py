"""Does keeping only what helps (stage 9, keep_what_helps.py) shrink the bad set while the gain stays?

The keep-what-helps methods hide the harmful part of the source network. In the almost-sure sense of
almost_surely.py they succeed if the bad set (the losing runs and the hurt test images) shrinks while the gain
stays. For every method, with each choice made on the validation split exactly as keep_what_helps.summarize makes
it, this repeats the measurements of almost_surely.py:
  runs    how often a run is better, or worse by > 1 point, than the ImageNet-only run on the same shots
  images  test images hurt or helped by >= 10 points in two halves that share no run, against the chance rate
"source alone" is the baseline (it reproduces almost_surely.py), and Food-101 is the control.

Usage, from the project root, after the evaluate step of keep_what_helps.py:
    python -I experiments/is_the_gain_real/bad_set.py   # -> outputs/keep_what_helps/bad_set.txt
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import almost_surely as A   # noqa: E402
import source_screen as S1         # noqa: E402
import credibility_checks as S4         # noqa: E402
import keep_what_helps as S9         # noqa: E402


def best(cands, sp, k):
    """The candidate (label, stored file, key) with the highest mean validation accuracy, as in S9.summarize."""
    return max(cands, key=lambda c: c[1][f"{c[2]}|{sp}|{k}|val_ba"].mean())


def correctness(s, yte, ye):
    """Correctness (draws x images) on the HAM10000 test lesions and the ISIC test set.

    Covers ImageNet-only and every method and seed (named f"{method}_s{seed}"), each at the options that
    keep_what_helps.summarize picks on validation."""
    rs = S1.readouts(S9.B)
    load = lambda name: np.load(S9.OUT / "preds" / f"{name}.npz")
    S_in = load("single_imagenet")
    S_src = {t: load(f"single_{s}_s{t}") for t in S9.SEEDS}
    S_bl = {(a, t): load(f"single_{S9.blend_name(a, s, t)}") for a in S9.ALPHAS for t in S9.SEEDS}
    F = {t: load(f"fuse_{s}_s{t}") for t in S9.SEEDS}
    E = {t: load(f"ens_{s}_s{t}") for t in S9.SEEDS}
    ham, isic = {}, {}

    def put(name, sp, k, src, key):
        ham.setdefault(name, {})[sp, k] = src[f"{key}|{sp}|{k}|test_pred"] == yte[sp][None]
        isic.setdefault(name, {})[sp, k] = src[f"{key}|{sp}|{k}|isic_pred"] == ye[None]

    for sp, k in itertools.product(S1.SPLITS, S1.KS):
        put("imagenet", sp, k, S_in, S9.chosen(S_in, sp, k, rs))
    for t, sp, k in itertools.product(S9.SEEDS, S1.SPLITS, S1.KS):
        alone = [("source", S_src[t], r) for r in rs]
        fused = [(f"{a}+{b}", F[t], f"{a}+{b}") for a, b in itertools.product(S9.FUSE, S9.FUSE)]
        choice = {
            "source alone": best(alone, sp, k),
            "fusion: CLS + CLS": ("cls+cls", F[t], "cls+cls"),
            "fusion: chosen input": best([("imagenet", S_in, r) for r in rs] + alone + fused, sp, k),
            "fusion: sparse (L1)": best([(f"l1_{c:g}", F[t], f"l1_{c:g}") for c in S9.L1_CS], sp, k),
            "blend": best([("a=0", S_in, r) for r in rs] + [(f"a={a:g}", S_bl[a, t], r) for a in S9.ALPHAS
                                                            for r in rs] + [("a=1", S_src[t], r) for r in rs], sp, k),
            "ensemble": best([(f"w={w:g}", E[t], f"w{int(round(100 * w)):03d}") for w in S9.WEIGHTS], sp, k)}
        for m, (_, src, key) in choice.items():
            put(f"{m}_s{t}", sp, k, src, key)
    return ham, isic


def main():
    tab, _ = S1.load_target("ham")
    y = tab["y"].values
    splits = S1.make_splits(y, tab["group"].values, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ham_labels = np.concatenate([yte[sp] for sp in S1.SPLITS])
    ye = S4.load_isic("isic_test")[0]["y"].values
    runs, imgs, cls = [], [], []
    for s in S9.SOURCES9:
        ham, isic = correctness(s, yte, ye)
        for m in S9.METHODS:
            for test, corr, ylab, labels in [("HAM10000", ham, yte, ham_labels), ("ISIC 2018 test", isic, ye, ye)]:
                row, _ = A.run_level(corr, ylab, m)
                runs.append(dict(row, test=test, source=s, method=m))
                D, a, b = A.per_image(corr, m, ham=test == "HAM10000")
                r, c = A.image_level(D, a, b, labels, m, test)
                imgs += [dict(x, source=s, method=m) for x in r]
                cls += [dict(x, source=s, method=m) for x in c]
        print("done", s, flush=True)
    R, I, C = pd.DataFrame(runs), pd.DataFrame(imgs), pd.DataFrame(cls)
    for name, df in [("bad_set_runs", R), ("bad_set_images", I), ("bad_set_classes", C)]:
        df.to_csv(S9.OUT / f"{name}.csv", index=False)
    T = R.merge(I, on=["test", "source", "method"])
    pct = lambda x: f"{100 * x:.1f}%"
    T = T.assign(**{"gain": T.mean_gain.round(2),
                    "P(better)": [f"{pct(r.p_better)} [{pct(r.p_lo)}, {pct(r.p_hi)}]" for r in T.itertuples()],
                    "P(worse by >1 pt)": T.p_worse_by_1pt.map(pct),
                    "hurt (chance)": [f"{r.hurt_both:.2f}% ({r.hurt_expected:.2f}%)" for r in T.itertuples()],
                    "helped (chance)": [f"{r.helped_both:.2f}% ({r.helped_expected:.2f}%)" for r in T.itertuples()]})
    cols = ["gain", "P(better)", "P(worse by >1 pt)", "hurt (chance)", "helped (chance)"]
    order = [(s, m) for s in S9.SOURCES9 for m in S9.METHODS]
    L = [f"The bad set after Stage 9 (DINO ViT-S; seeds {S9.SEEDS}; every choice on the validation split, as "
         "stage9.summarize). Runs are paired with the ImageNet-only run on the same shots.",
         "gain = mean balanced-accuracy gain over ImageNet-only, points (equals summary.txt's point estimate); "
         "P(better) with a cluster bootstrap over seeds and splits;",
         f"hurt / helped = % of test images moved >= {int(100 * A.TAU)} points in both halves (seeds "
         f"{S9.SEEDS[:len(S9.SEEDS) // 2]} on the first half of the shot draws vs the rest on the second half); "
         "chance = the rate if the halves were independent.", ""]
    for test in ["ISIC 2018 test", "HAM10000"]:
        L += [f"{test}:\n", T[T.test == test].set_index(["source", "method"])[cols].reindex(order).to_string(), ""]
    C = C[C.test == "ISIC 2018 test"]
    L += ["Change per class on the ISIC test set (points of per-image accuracy over ImageNet-only; 95% interval over "
          "seeds and images):\n",
          C.assign(txt=[f"{r.change:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]" for r in C.itertuples()])
          .pivot_table(index=["source", "method"], columns="cls", values="txt", aggfunc="first")
          .reindex(order)[A.CLASSES].to_string()]
    txt = "\n".join(L)
    (S9.OUT / "bad_set.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
