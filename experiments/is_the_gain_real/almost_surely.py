"""Is the PlantVillage gain "almost sure", with few losing runs and no systematic set of hurt images?

DINO ViT-S with 6 training seeds per source. The predictions are the screen's on HAM10000 (stage 1, source_screen.py)
and the credibility checks' on the held-out ISIC 2018 test set (stage 4, credibility_checks.py), with classifiers
trained on HAM10000 shots. Food-101 is the control, and PlantVillage with healthy-vs-diseased labels is a second
positive source.

(1) Run level. A run is one training seed x split x k x shot draw, and each source run is paired with the
    ImageNet-only run on the same shots. How often is the source run better, and how bad is the bad tail? Intervals
    come from a cluster bootstrap over training seeds and splits, since runs that share them are not independent.
(2) Image level. Each test image's accuracy over the runs, source minus ImageNet. Is the set of images it hurts
    negligible and unsystematic? The runs are cut into two halves that share no run, ImageNet runs included (the
    first half of the seeds on the first half of the shot draws, the second half on the second half), so their
    agreement can only come from a real per-image effect. The measures are the split-half correlation, and the
    images hurt or helped by at least TAU in both halves against the rate expected if the halves were independent.
    Also the change per class, with intervals over seeds and images.
(3) Where the losing runs come from. P(better) once the paired gain is averaged over the randomness one controls
    (which source network, that is its training seed) or does not (which shots), and the spread of the gain from
    each.
(4) Which images are hurt. How much they lose in the other half (free of selection), ImageNet's own accuracy on
    them, and whether Food-101 hurts the same images.

Usage, from the project root:
    python -I experiments/is_the_gain_real/almost_surely.py   # -> outputs/credibility_checks/almost_surely.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(p for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):   # every experiment folder
    sys.path.insert(0, str(_d))
import second_pilot as Q   # noqa: E402
import source_screen as S1  # noqa: E402
import credibility_checks as S4  # noqa: E402

B = "vits_dino"
SEEDS = S1.SEEDS + S4.EXTRA_SEEDS
SOURCES = ["plant", "plant_disease2", "food"]
CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
TAU = 0.10          # an image counts as hurt / helped if its accuracy over the runs moves by at least 10 points
N_BOOT = 2000


def ham_correct(S, sp, k, yte):
    """Correctness (draws x test images) at the readout chosen on validation, as in the screen (stage 1)."""
    r = max(S1.readouts(B), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
    return S[f"{r}|{sp}|{k}|test_pred"] == yte[None]


def ba(correct, y):
    """Balanced accuracy of each row of a (runs x images) correctness array."""
    return np.mean([correct[:, y == c].mean(1) for c in range(7)], 0)


def load():
    """Correctness arrays ham[cond][sp, k] (draws x images) and isic[cond][sp, k] (draws x 1512)."""
    tab, _ = S1.load_target("ham")
    y = tab["y"].values
    splits = S1.make_splits(y, tab["group"].values, 7)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    ye = S4.load_isic("isic_test")[0]["y"].values
    conds = ["imagenet"] + [f"{s}_s{t}" for s in SOURCES for t in SEEDS]
    ham, isic = {}, {}
    for c in conds:
        P = np.load(S1.OUT / B / "ham" / f"preds_{c}.npz")
        E = np.load(S4.OUT / B / "isic_test" / f"ext_{c}.npz")
        ham[c] = {(sp, k): ham_correct(P, sp, k, yte[sp]) for sp in S1.SPLITS for k in S1.KS}
        isic[c] = {(sp, k): E[f"best|{sp}|{k}"] == ye[None] for sp in S1.SPLITS for k in S1.KS}
    return ham, isic, yte, ye, splits


def run_level(corr, ylab, s):
    """Paired gains G[t, sp, k, draw] in points, and their summary row.

    ylab is {sp: labels} for HAM10000, or one label vector for every split for ISIC."""
    yl = (lambda sp: ylab[sp]) if isinstance(ylab, dict) else (lambda sp: ylab)
    G = np.array([[[100 * (ba(corr[f"{s}_s{t}"][sp, k], yl(sp)) - ba(corr["imagenet"][sp, k], yl(sp)))
                    for k in S1.KS] for sp in S1.SPLITS] for t in SEEDS])
    rng = np.random.RandomState(0)
    boot = []
    for _ in range(N_BOOT):
        g = G[rng.randint(0, len(SEEDS), len(SEEDS))][:, rng.randint(0, len(S1.SPLITS), len(S1.SPLITS))]
        boot.append((g > 0).mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    row = dict(source=s, runs=G.size, p_better=(G > 0).mean(), p_lo=lo, p_hi=hi, p_tie=(G == 0).mean(),
               mean_gain=G.mean(), q05_gain=np.percentile(G, 5), p_worse_by_1pt=(G < -1).mean(),
               cells_better=f"{int((G.mean((2, 3)) > 0).sum())}/{G.shape[0] * G.shape[1]}")
    for i, k in enumerate(S1.KS):
        row[f"p_better_k{k}"] = (G[:, :, i] > 0).mean()
    return row, G


LEVELS = {"1 network, 1 shot set": lambda G: G,
          "mean of 6 networks, 1 shot set": lambda G: G.mean(0),
          "1 network, mean of 20 shot sets": lambda G: G.mean(3),
          "mean of networks and shot sets": lambda G: G.mean((0, 3))}


def averaging(G, s, test):
    """P(better) as the gain G[t, sp, k, draw] is averaged over source networks, shot sets or both.

    The interval uses the same cluster bootstrap. The SD of the gain from each source of randomness comes from a
    two-way analysis of variance in each split x k cell."""
    rng = np.random.RandomState(0)
    boot = {n: [] for n in LEVELS}
    for _ in range(N_BOOT):
        g = G[rng.randint(0, len(SEEDS), len(SEEDS))][:, rng.randint(0, len(S1.SPLITS), len(S1.SPLITS))]
        for n, f in LEVELS.items():
            boot[n].append((f(g) > 0).mean())
    row = dict(test=test, source=s)
    for n, f in LEVELS.items():
        lo, hi = np.percentile(boot[n], [2.5, 97.5])
        row[n] = f"{100 * (f(G) > 0).mean():.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    T, D = G.shape[0], G.shape[3]
    comp = []
    for sp in range(G.shape[1]):
        for i in range(G.shape[2]):
            M = G[:, sp, i, :]
            r, c, m = M.mean(1), M.mean(0), M.mean()
            ms_res = ((M - r[:, None] - c[None] + m) ** 2).sum() / ((T - 1) * (D - 1))
            comp.append([max((D * ((r - m) ** 2).sum() / (T - 1) - ms_res) / D, 0),
                         max((T * ((c - m) ** 2).sum() / (D - 1) - ms_res) / T, 0), ms_res])
    net, shots, inter = np.sqrt(np.mean(comp, 0))
    row.update({"SD: network": net, "SD: shot set": shots, "SD: network x shot set": inter,
                "SD: split and k": G.mean((0, 3)).std(ddof=1)})
    return row


def per_image(corr, s, ham):
    """Change in each test image's accuracy over the runs, source minus ImageNet.

    Returns D (seeds x images, all draws) and two halves with no run in common (seeds 0-2 on draws 0-9, seeds 3-5 on
    draws 10-19). On HAM10000 each split has its own test lesions, so a unit is a (split, image) pair. On ISIC every
    image is in every run."""
    def change(t, draws):
        parts = [np.mean([corr[f"{s}_s{t}"][sp, k][draws].mean(0) - corr["imagenet"][sp, k][draws].mean(0)
                          for k in S1.KS], 0) for sp in S1.SPLITS]
        return np.concatenate(parts) if ham else np.mean(parts, 0)
    draws = np.arange(S1.REPEATS)
    half = len(SEEDS) // 2
    D = np.array([change(t, draws) for t in SEEDS])
    a = np.mean([change(t, draws[:len(draws) // 2]) for t in SEEDS[:half]], 0)
    b = np.mean([change(t, draws[len(draws) // 2:]) for t in SEEDS[half:]], 0)
    return D, a, b


def imagenet_acc(corr, ham):
    """Each test image's accuracy with ImageNet-only features, over every run (same units as per_image)."""
    parts = [np.mean([corr["imagenet"][sp, k].mean(0) for k in S1.KS], 0) for sp in S1.SPLITS]
    return np.concatenate(parts) if ham else np.mean(parts, 0)


def which_images(halves, acc, test, s):
    """Describe the images hurt or helped in both halves.

    Gives their change in the other half when picked on one (free of selection bias), ImageNet's accuracy on them,
    and the share that Food-101 also hurts, against Food-101's rate on all images."""
    a, b = halves[test, s]
    hurt, helped = (a <= -TAU) & (b <= -TAU), (a >= TAU) & (b >= TAU)
    row = dict(test=test, source=s,
               hurt_change_other_half=100 * np.mean(np.r_[b[a <= -TAU], a[b <= -TAU]]),
               helped_change_other_half=100 * np.mean(np.r_[b[a >= TAU], a[b >= TAU]]),
               imagenet_acc_hurt=100 * acc[test][hurt].mean(), imagenet_acc_helped=100 * acc[test][helped].mean(),
               imagenet_acc_all=100 * acc[test].mean())
    if s != "food":
        fa, fb = halves[test, "food"]
        food_hurt = (fa <= -TAU) & (fb <= -TAU)
        row.update(also_hurt_by_food=100 * food_hurt[hurt].mean(), food_hurt_all=100 * food_hurt.mean())
    return row


def image_level(D, a, b, labels, s, test):
    hurt_a, hurt_b, help_a, help_b = a <= -TAU, b <= -TAU, a >= TAU, b >= TAU
    rows = [dict(test=test, source=s, images=D.shape[1], mean_change=100 * D.mean(),
                 r_split_half=np.corrcoef(a, b)[0, 1],
                 hurt_both=100 * (hurt_a & hurt_b).mean(), hurt_expected=100 * hurt_a.mean() * hurt_b.mean(),
                 helped_both=100 * (help_a & help_b).mean(), helped_expected=100 * help_a.mean() * help_b.mean(),
                 hurt_any=100 * (D.mean(0) <= -TAU).mean(), helped_any=100 * (D.mean(0) >= TAU).mean())]
    rng = np.random.RandomState(0)
    cls = []
    for c, name in enumerate(CLASSES):
        Dc = D[:, labels == c]
        boot = [Dc[rng.randint(0, len(SEEDS), len(SEEDS))][:, rng.randint(0, Dc.shape[1], Dc.shape[1])].mean()
                for _ in range(N_BOOT)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        both = (hurt_a & hurt_b)[labels == c]
        cls.append(dict(test=test, source=s, cls=name, images=Dc.shape[1], change=100 * Dc.mean(), lo=100 * lo,
                        hi=100 * hi, hurt_both=100 * both.mean()))
    return rows, cls


def main():
    ham, isic, yte, ye, splits = load()
    ham_labels = np.concatenate([yte[sp] for sp in S1.SPLITS])
    acc = {"HAM10000": imagenet_acc(ham, True), "ISIC 2018 test": imagenet_acc(isic, False)}
    runs, levels, imgs, cls, halves, gains = [], [], [], [], {}, []
    idx = pd.MultiIndex.from_product([SEEDS, list(S1.SPLITS), S1.KS, range(S1.REPEATS)],
                                     names=["seed", "split", "k", "draw"])
    for s in SOURCES:
        for test, corr, ylab in [("HAM10000", ham, yte), ("ISIC 2018 test", isic, ye)]:
            row, G = run_level(corr, ylab, s)
            runs.append(dict(test=test, **row))
            gains.append(pd.DataFrame(dict(test=test, source=s, gain=G.ravel()), index=idx).reset_index())
            levels.append(averaging(G, s, test))
            D, a, b = per_image(corr, s, ham=not test.startswith("ISIC"))
            halves[test, s] = a, b
            r, c = image_level(D, a, b, ye if test.startswith("ISIC") else ham_labels, s, test)
            imgs += r; cls += c
        print("done", s, flush=True)
    which = [which_images(halves, acc, test, s) for s in SOURCES for test in acc]
    R, I, C = pd.DataFrame(runs), pd.DataFrame(imgs), pd.DataFrame(cls)
    V, W = pd.DataFrame(levels), pd.DataFrame(which)
    for name, df in [("almost_surely_runs", R), ("almost_surely_images", I), ("almost_surely_classes", C),
                     ("almost_surely_levels", V), ("almost_surely_which", W),
                     ("almost_surely_gains", pd.concat(gains))]:
        df.to_csv(S4.OUT / f"{name}.csv", index=False)
    pd.set_option("display.width", 250)
    pct = lambda x: f"{100 * x:.1f}%"
    R2 = R.assign(**{"P(better)": [f"{pct(r.p_better)} [{pct(r.p_lo)}, {pct(r.p_hi)}]" for r in R.itertuples()],
                     "P(worse by >1 pt)": R.p_worse_by_1pt.map(pct), "5th pct gain": R.q05_gain.round(1),
                     "mean gain": R.mean_gain.round(2)},
                  **{f"P(better), k={k}": R[f"p_better_k{k}"].map(pct) for k in S1.KS})
    cols = ["test", "source", "runs", "P(better)"] + [f"P(better), k={k}" for k in S1.KS] + \
        ["mean gain", "5th pct gain", "P(worse by >1 pt)", "cells_better"]
    L = [f"Is the gain almost sure? DINO ViT-S; source seeds {SEEDS}; runs = seed x split x k x shot draw, each paired "
         "with the ImageNet-only run on the same shots; balanced accuracy in points.", "",
         "(1) Run level (interval: cluster bootstrap over seeds and splits):\n", R2[cols].to_string(index=False), "",
         f"(2) Image level: change in each test image's accuracy over the runs (source minus ImageNet). Hurt / helped = "
         f"moved by >= {int(100 * TAU)} points; 'both halves' = in seeds {SEEDS[:len(SEEDS) // 2]} on the first half "
         f"of the shot draws and in seeds {SEEDS[len(SEEDS) // 2:]} on the second half (no run in common); "
         "'expected' = the rate if the halves were independent (no systematic effect). Percent of images:\n",
         I.round(2).to_string(index=False), "",
         "Change per class (points of per-image accuracy; 95% interval over seeds and images; % hurt in both halves):\n",
         C.assign(txt=[f"{r.change:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] ({r.hurt_both:.0f}% hurt)" for r in C.itertuples()])
         .pivot_table(index=["test", "source"], columns="cls", values="txt", aggfunc="first")[CLASSES].to_string(), "",
         "(3) Where the losing runs come from. P(source better) once the paired gain is averaged over the six source "
         "networks (training seeds) and/or the 20 shot sets, same cluster bootstrap; and the SD of the gain (points) "
         "from each source of randomness:\n", V.round(2).to_string(index=False), "",
         "(4) Which images are hurt (hurt / helped = in both halves). Change in the other half = mean change, in the "
         "half not used to pick them, of images picked as hurt / helped in one half (no selection bias). ImageNet "
         "accuracy over all runs. also_hurt_by_food = share of these hurt images that Food-101 also hurts in both "
         "halves, against food_hurt_all, its rate on every image. Points / percent:\n", W.round(1).to_string(index=False)]
    txt = "\n".join(L)
    (S4.OUT / "almost_surely.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
