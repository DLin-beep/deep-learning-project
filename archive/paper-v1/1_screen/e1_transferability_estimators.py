"""Do standard transferability estimators predict the screen's gains?

LogME, an H-score with shrinkage and GBC are scored for every network of the screen (4 backbones, each with ImageNet
and 4 sources x 3 seeds) on each target's never-test images. The tests were fixed before
any run.

Steps (each runs as a SLURM job, see longleaf/1_screen/transferability_estimators/):
  score       the three estimators for every network, target and readout (CPU)
  summarize   the tests and the summary (CPU)
EST_QUICK=1 scores DINO ViT-S on HAM10000 with one seed only, into pilot/out_s38/quick.
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P   # noqa: E402
import e1_screen as S1  # noqa: E402

QUICK = os.environ.get("EST_QUICK") == "1"
OUT = P.ROOT / "pilot" / "out_s38" / ("quick" if QUICK else "")
ESTIMATORS = ["logme", "hscore", "gbc"]
N_PERM = 20000


# ---------------------------------------------------------------- estimators
def logme(F, y):
    """LogME (You et al. 2021): the mean per-class log evidence of Bayesian linear regression on one-hot labels."""
    F = F.astype(np.float64)
    N, D = F.shape
    v, s, vh = np.linalg.svd(F.T @ F, full_matrices=True)
    ev = []
    for c in np.unique(y):
        y_ = (y == c).astype(np.float64)
        tmp = vh @ (F.T @ y_)
        alpha, beta, lam = 1.0, 1.0, 1.0
        for _ in range(11):
            gamma = (s / (s + lam)).sum()
            m = v @ (tmp * beta / (alpha + beta * s))
            alpha_de = (m * m).sum()
            alpha = gamma / (alpha_de + 1e-5)
            beta_de = ((y_ - F @ m) ** 2).sum()
            beta = (N - gamma) / (beta_de + 1e-5)
            new_lam = alpha / beta
            if abs(new_lam - lam) / lam < 0.01:
                break
            lam = new_lam
        ev.append((D / 2 * np.log(alpha) + N / 2 * np.log(beta) - 0.5 * np.log(alpha + beta * s).sum()
                   - beta / 2 * (beta_de + 1e-5) - alpha / 2 * (alpha_de + 1e-5) - N / 2 * np.log(2 * np.pi)) / N)
    return float(np.mean(ev))


def hscore(F, y):
    """Regularized H-score (Ibrahim et al. 2022): tr(cov(f)^-1 cov(E[f|y])), Ledoit-Wolf shrinkage."""
    from sklearn.covariance import LedoitWolf
    F = F - F.mean(0)
    Mc = np.zeros_like(F)
    for c in np.unique(y):
        Mc[y == c] = F[y == c].mean(0)
    return float(np.trace(np.linalg.solve(LedoitWolf().fit(F).covariance_, np.cov(Mc, rowvar=False))))


def gbc(F, y, dim=64):
    """GBC (Pandy et al. 2022): PCA to 64 dimensions, a diagonal Gaussian per class, minus the summed pairwise
    Bhattacharyya coefficients."""
    from sklearn.decomposition import PCA
    Z = PCA(min(dim, F.shape[1]), random_state=0).fit_transform(F)
    st = {c: (Z[y == c].mean(0), Z[y == c].var(0) + 1e-6) for c in np.unique(y) if (y == c).sum() > 1}
    tot = 0.0
    for a, b in itertools.permutations(st, 2):
        (ma, va), (mb, vb) = st[a], st[b]
        v = (va + vb) / 2
        tot += np.exp(-(0.125 * ((ma - mb) ** 2 / v).sum()
                        + 0.5 * (np.log(v).sum() - 0.5 * (np.log(va).sum() + np.log(vb).sum()))))
    return -float(tot)


# ---------------------------------------------------------------- scores
def never_test(g, splits):
    test = set().union(*(set(g[splits[sp]["te"]]) for sp in S1.SPLITS))
    return np.flatnonzero(~pd.Series(g).isin(test).values)


def _score_job(b, t, cond, y, keep):
    """The three estimators at every readout of one network on one target (runs in a worker process)."""
    import warnings
    warnings.filterwarnings("ignore")
    F = np.load(S1.OUT / b / t / f"feats_{cond}.npz")
    assert np.array_equal(F["y"], y), (b, t, cond)
    rows = []
    for r in S1.readouts(b):
        X, dims = S1.readout(F, r, b)
        X = X[keep].astype(np.float64)
        sd = X.std(0)
        sd[sd < 1e-8] = 1.0
        X = (X - X.mean(0)) / sd
        if dims is not None:                        # each stage gets equal total weight, as in our classifier
            X *= np.concatenate([np.full(d, np.sqrt(sum(dims) / (len(dims) * d))) for d in dims])
        rows.append(dict(backbone=b, target=t, cond=cond, family=S1.family(cond), readout=r, n=len(keep),
                         dims=X.shape[1], logme=logme(X, y[keep]), hscore=hscore(X, y[keep]), gbc=gbc(X, y[keep])))
    return rows


def score():
    from joblib import Parallel, delayed
    jobs = []
    for t in (["ham"] if QUICK else S1.TARGETS):
        tab, _ = S1.load_target(t)
        y, g, nc = tab["y"].values, tab["group"].values, S1.n_classes(t)
        keep = never_test(g, S1.make_splits(y, g, nc))
        print(f"{t}: {len(keep)} of {len(y)} images are never in a test set", flush=True)
        seeds = S1.SEEDS[:1] if QUICK else S1.SEEDS
        for b in (["vits_dino"] if QUICK else S1.BACKBONES):
            conds = ["imagenet"] + [f"{s}_s{seed}" for s in S1.MAIN_SOURCES for seed in seeds]
            jobs += [(b, t, c, y, keep) for c in conds]
    rows = Parallel(n_jobs=S1.cpus(), verbose=2)(delayed(_score_job)(*j) for j in jobs)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(OUT / "scores.csv", index=False)
    print(df.round(4).to_string(index=False))


# ---------------------------------------------------------------- tests
def _ranks(x):
    from scipy.stats import rankdata
    return rankdata(x)


def within_rho(x, yr, cells):
    """The mean over cells of the Spearman correlation of x with the gains (yr: the gains' ranks within each cell)."""
    out = []
    for ix in cells:
        a, b = _ranks(x[ix]), yr[ix]
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        out.append((a * b).sum() / den if den > 0 else 0.0)
    return float(np.mean(out))


def pooled_test(d, col, rng):
    cell = (d.backbone + "|" + d.target).values
    cells = [np.flatnonzero(cell == c) for c in np.unique(cell)]
    yr = np.zeros(len(d))
    for ix in cells:
        yr[ix] = _ranks(d.gain.values[ix])
    x = d[col].values
    obs = within_rho(x, yr, cells)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        xp = x.copy()
        for ix in cells:
            xp[ix] = x[rng.permutation(ix)]
        null[i] = within_rho(xp, yr, cells)
    return obs, float(np.mean(np.abs(null) >= abs(obs) - 1e-12))


def backbone_test(d, col):
    """Per-backbone test, built like the paper's attribute test. Regresses the gain on the change with an intercept per
    target, and permutes the changes exactly among the sources within each target (two-sided)."""
    X0 = pd.get_dummies(d.target).values.astype(float)
    beta = lambda x: np.linalg.lstsq(np.column_stack([X0, x]), d.gain.values, rcond=None)[0][-1]
    x = d[col].values
    obs = beta(x)
    blocks = [np.flatnonzero(d.target.values == t) for t in d.target.unique()]
    null = []
    for combo in itertools.product(*[list(itertools.permutations(bk)) for bk in blocks]):
        xp = x.copy()
        for bk, p in zip(blocks, combo):
            xp[bk] = x[list(p)]
        null.append(beta(xp))
    return obs, float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), len(null)


def summarize():
    sc = pd.read_csv(OUT / "scores.csv")
    best = sc.groupby(["backbone", "target", "cond", "family"])[ESTIMATORS].max().reset_index()
    fam = best.groupby(["backbone", "target", "family"])[ESTIMATORS].mean().reset_index()
    base = fam[fam.family == "imagenet"].set_index(["backbone", "target"])
    d = fam[fam.family != "imagenet"].copy().reset_index(drop=True)
    for e in ESTIMATORS:
        d["d_" + e] = d[e].values - base.loc[list(zip(d.backbone, d.target)), e].values
    g = pd.read_csv(S1.OUT / "gains.csv")
    g = g[(g.b == "imagenet") & (g.readout == "best") & (g.k == "mean") & g.a.isin(S1.MAIN_SOURCES)]
    d = d.merge(g[["backbone", "target", "a", "gain"]].rename(columns={"a": "family"}),
                on=["backbone", "target", "family"], validate="one_to_one")
    assert len(d) == len(S1.BACKBONES) * len(S1.TARGETS) * len(S1.MAIN_SOURCES), len(d)
    d.to_csv(OUT / "table.csv", index=False)
    rng = np.random.RandomState(0)
    pooled, per = [], []
    for e in ESTIMATORS:
        rho, p = pooled_test(d, "d_" + e, rng)
        pooled.append(dict(estimator=e, mean_within_cell_spearman=rho, perm_p=p, cells=12, pairs=len(d)))
        for b in S1.BACKBONES:
            bt, pb, n = backbone_test(d[d.backbone == b].reset_index(drop=True), "d_" + e)
            per.append(dict(estimator=e, backbone=b, beta=bt, perm_p=pb, permutations=n))
    pooled, per = pd.DataFrame(pooled), pd.DataFrame(per)
    pooled.to_csv(OUT / "pooled.csv", index=False)
    per.to_csv(OUT / "per_backbone.csv", index=False)
    names = {"logme": "LogME", "hscore": "H-score", "gbc": "GBC"}
    verdict = pd.DataFrame([dict(rule=f"E{i + 1}", test=f"{names[r.estimator]}'s change ranks the gains",
                                 value=f"rho {r.mean_within_cell_spearman:+.2f}, p {r.perm_p:.4f}",
                                 holds=bool(r.mean_within_cell_spearman > 0 and r.perm_p < 0.05))
                            for i, r in enumerate(pooled.itertuples())])
    verdict.to_csv(OUT / "verdict.csv", index=False)
    show = d.assign(**{c: d[c].round(4) for c in ["d_logme", "d_hscore", "d_gbc"]}, gain=d.gain.round(2))
    txt = ("Leaves to Lesions -- do standard transferability estimators predict the screen's gains? (tests fixed in "
           "pilot/1_screen/plan_transferability_estimators.md before any run)\n\n"
           "Each network's estimator at its best readout on the target's never-test images, mean over 3 seeds, minus "
           "ImageNet's; gain as in Table 1 (points, best readout, mean over k):\n\n"
           + show[["backbone", "target", "family", "gain", "d_logme", "d_hscore", "d_gbc"]].to_string(index=False)
           + "\n\nPooled test (mean within-cell Spearman over the 12 backbone-target cells; two-sided permutation p, "
           f"{N_PERM} within-cell shuffles):\n\n" + pooled.round(4).to_string(index=False)
           + "\n\nPer backbone, as the paper's attribute test (gain on the change, intercept per target, exact "
           "permutation p, two-sided):\n\n" + per.round(4).to_string(index=False)
           + "\n\nPre-registered predictions:\n\n" + verdict.to_string(index=False)
           + f"\n\nReading: {int(verdict.holds.sum())} of 3 hold.\n")
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["score", "summarize"])
    {"score": score, "summarize": summarize}[ap.parse_args().step]()
