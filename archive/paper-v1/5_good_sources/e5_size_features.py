"""Which feature cues change with source size, and do they account for the source-size effect (stage 14)?

No network is trained. The tests and decision rules were fixed before any run. The
66 networks of the source-size test (e5_source_size.py; PlantVillage healthy vs diseased, 1,350-43,200 images,
10 epochs or 840 steps, 6 seeds) and ImageNet-only DINO ViT-S are measured on
  the 2,594 ISIC 2018 Task 1-2 training images (lesion masks, dermoscopic attributes):
    L  lesion-specific CLS attention (points, the statistic of e3_where_it_looks.py)
    S  lesion-versus-skin separability of the final patch tokens (d' of a probe scored on held-out images)
    A  dermoscopic-attribute probes on the CLS features (mean AUROC over the five attributes, as in e2_credibility.py)
  and the 1,000 PlantVillage images that the source-size test held out from every size:
    P  38-class species x disease probe on the CLS features (cross-validated balanced accuracy).
Steps (SLURM jobs in longleaf/5_good_sources/size_features/):
  prepare            the fixed lesion / skin patch sample (CPU)
  extract --task t   attribute-image features, attention, patch tokens and plant features of seed t's 11 networks
                     (+ ImageNet-only on task 0) (GPU; t in 0-5)
  summarize          probes, tests and verdict -> pilot/out_s14/summary.txt (CPU)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _d in sorted(Path(__file__).resolve().parents[1].glob("[1-9]_*")):   # the paper's nine experiments
    sys.path.insert(0, str(_d))
import e1_pilot as P        # noqa: E402
import e1_screen as S1      # noqa: E402
import e2_credibility as S4      # noqa: E402
import e3_where_it_looks as S7      # noqa: E402
import e5_source_size as S13    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s14"
B = "vits_dino"
SEEDS = S13.SEEDS
VARIANTS = S13.ARM_E + [s for s in S13.ARM_S if s not in S13.ARM_E]
LESION, SKIN, PER_IMAGE, MIN_EACH = 0.75, 0.05, 8, 2   # patch lesion fractions; patches per class per image
MIN_CLASS = 10                                          # plant classes with fewer held-out images are left out
CUES = {"L": "lesion attention, points", "S": "lesion-vs-skin separability, d'", "A": "attribute AUROC"}
NAMES = dict(CUES, P="plant 38-class balanced accuracy")


def prepare():
    """The fixed patch sample: up to PER_IMAGE lesion and skin patches from every image with at least MIN_EACH of
    each, and a fixed half of the images on which the separability probe is fitted."""
    M = np.load(S7.OUT / "lesion_patches.npy")
    fit = np.zeros(len(M), bool)
    fit[np.random.RandomState(1).permutation(len(M))[: len(M) // 2]] = True
    rng, rows = np.random.RandomState(0), []
    for i, m in enumerate(M):
        les, skin = np.flatnonzero(m >= LESION), np.flatnonzero(m <= SKIN)
        if len(les) < MIN_EACH or len(skin) < MIN_EACH:
            continue
        for lab, where in [(1, les), (0, skin)]:
            rows += [(i, p, lab, fit[i]) for p in rng.choice(where, min(PER_IMAGE, len(where)), replace=False)]
    img, patch, label, half = map(np.array, zip(*rows))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "patch_index.npz", img=img, patch=patch, label=label, fit=half)
    print(f"{len(set(img))} of {len(M)} images have both; {label.sum()} lesion and {(label == 0).sum()} skin patches; "
          f"{half.mean():.2f} of the patches in the fitting half", flush=True)


def conditions(task):
    return [f"{s}_s{SEEDS[task]}" for s in VARIANTS] + (["imagenet"] if task == 0 else [])


@torch.no_grad()
def extract(task):
    conds = conditions(task)
    S4.extract_conditions(B, "isic_attr", conds)            # block and CLS features of the attribute images
    dev = P.device()
    _, images = S4.load_isic("isic_attr")
    idx = dict(np.load(OUT / "patch_index.npz"))
    held = S1._plantvillage_binary()[1]
    mean, std = S1.norm_stats(B)
    mean = torch.tensor(mean).view(1, 3, 1, 1).to(dev); std = torch.tensor(std).view(1, 3, 1, 1).to(dev)
    for d in ["attn", "patches", "plant"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    for cond in conds:
        if (OUT / "plant" / f"{cond}.npy").exists():
            continue
        t0 = time.time()
        m = S1.build(B, cond).eval().to(dev)
        attn = m.blocks[-1].attn
        attn.fused_attn = False                           # explicit softmax path, so the weights can be read
        got = []
        h = attn.attn_drop.register_forward_hook(lambda mod, inp, out: got.append(inp[0][:, :, 0, m.num_prefix_tokens:]))
        A, T = [], []
        for s in range(0, len(images), 128):
            x = torch.from_numpy(np.array(images[s:s + 128])).to(dev).float().div_(255)
            got.clear()
            tok = m.forward_features((x - mean) / std)[:, m.num_prefix_tokens:]     # patch tokens after the final norm
            A.append(got[0].float().cpu().numpy().astype(np.float16))               # (batch, heads, 196)
            sel = (idx["img"] >= s) & (idx["img"] < s + len(x))
            T.append(tok[torch.as_tensor(idx["img"][sel] - s, device=dev), torch.as_tensor(idx["patch"][sel], device=dev)]
                     .float().cpu().numpy().astype(np.float16))
        h.remove()
        np.save(OUT / "attn" / f"{cond}.npy", np.concatenate(A))
        np.save(OUT / "patches" / f"{cond}.npy", np.concatenate(T))
        dl = torch.utils.data.DataLoader(P.ImageList(held, P.EVAL_TF), batch_size=128, num_workers=min(6, S1.cpus()))
        C = [m.forward_features(x.to(dev))[:, 0].float().cpu().numpy().astype(np.float16) for x, _ in dl]
        np.save(OUT / "plant" / f"{cond}.npy", np.concatenate(C))                    # CLS after the final norm
        print(f"{cond}: {time.time() - t0:.0f}s", flush=True)
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- summary
def _measures(cond, M, perm, idx, attrs, plant_y, keep):
    """L, S, A and P for one network."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    warnings.filterwarnings("ignore")
    on, shuffled, _ = S7.on_lesion(np.load(OUT / "attn" / f"{cond}.npy"), M, perm)
    out = dict(cond=cond, L=100 * float((on - shuffled).mean()))
    X, y, f = np.load(OUT / "patches" / f"{cond}.npy").astype(np.float32), idx["label"], idx["fit"]
    assert len(X) == len(y), (cond, len(X), len(y))
    mu, sd = X[f].mean(0), X[f].std(0)
    sd[sd < 1e-8] = 1.0
    s = LogisticRegression(C=0.1, max_iter=3000).fit((X[f] - mu) / sd, y[f]).decision_function((X[~f] - mu) / sd)
    yt = y[~f]
    out["S"] = float((s[yt == 1].mean() - s[yt == 0].mean()) / np.sqrt((s[yt == 1].var() + s[yt == 0].var()) / 2))
    out["S_auroc"] = float(roc_auc_score(yt, s))
    res = S4._probe_job(S4.OUT / B / "isic_attr" / f"feats_{cond}.npz", B, attrs)
    out.update({f"A_{a}": res["cls", a] for a in attrs})
    out["A"] = float(np.mean([res["cls", a] for a in attrs]))
    Xp, yp = np.load(OUT / "plant" / f"{cond}.npy").astype(np.float32)[keep], plant_y[keep]
    pred = np.empty_like(yp)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, yp):
        mu, sd = Xp[tr].mean(0), Xp[tr].std(0)
        sd[sd < 1e-8] = 1.0
        pred[te] = LogisticRegression(C=0.1, max_iter=3000).fit((Xp[tr] - mu) / sd, yp[tr]).predict((Xp[te] - mu) / sd)
    out["P"] = float(balanced_accuracy_score(yp, pred))
    return out


def summarize():
    import e5_size_vs_distance as D
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr
    M = np.load(S7.OUT / "lesion_patches.npy").astype(np.float64)
    q = np.random.RandomState(1).permutation(len(M))
    perm = np.empty_like(q)
    perm[q] = np.roll(q, -1)                      # shuffled baseline: each image with the next in a random cycle
    idx = dict(np.load(OUT / "patch_index.npz"))
    tab = S4.load_isic("isic_attr")[0]
    attrs = {a: tab[a].values for a in S4.ATTRS}
    names = np.array([Path(f).parent.name for f, _ in S1._plantvillage_binary()[1]])
    counts = pd.Series(names).value_counts()
    keep = np.array([counts[n] >= MIN_CLASS for n in names])
    plant_y = pd.factorize(names)[0]
    conds = ["imagenet"] + [f"{s}_s{t}" for s in VARIANTS for t in SEEDS]
    R = pd.DataFrame(Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(_measures)(c, M, perm, idx, attrs, plant_y, keep) for c in conds))
    R = R.merge(pd.read_csv(S13.OUT / "dose_networks.csv")[["cond", "isic_gain", "ham_gain"]], on="cond", how="left")
    R.loc[R.cond == "imagenet", ["isic_gain", "ham_gain"]] = 0.0
    R["source"] = [S1.family(c) for c in R.cond]
    R["seed"] = [int(c.rsplit("_s", 1)[1]) if c != "imagenet" else -1 for c in R.cond]
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "measures.csv", index=False)
    N = R[R.source.isin(VARIANTS)]
    assert len(N) == len(VARIANTS) * len(SEEDS) and N.isic_gain.notna().all()

    def slope(m, arm):
        def f(d):
            a = d[d.source.isin(arm)]
            return np.polyfit(np.log2(a.source.map(S1.size_n).values), a[m].values, 1)[0]
        return f

    sd = {m: N[m].std() for m in NAMES}

    def fit(m, which, gain="isic_gain"):          # gain ~ measure (per SD across the 66 networks) + log2(size)
        def f(d):
            X = np.column_stack([np.ones(len(d)), d[m].values / sd[m], np.log2(d.source.map(S1.size_n).values)])
            return np.linalg.lstsq(X, d[gain].values, rcond=None)[0][1 + which]
        return f

    def within(m):
        def f(d):
            c = d.groupby("source")[[m, "isic_gain"]].transform(lambda s: s - s.mean())
            return spearmanr(c[m], c["isic_gain"])[0]
        return f

    rows = []
    for m in NAMES:
        for test, stat in [("slope per doubling, arm E (10 epochs)", slope(m, S13.ARM_E)),
                           ("slope per doubling, arm S (840 steps)", slope(m, S13.ARM_S)),
                           ("ISIC gain per SD of the measure, given size", fit(m, 0)),
                           ("ISIC gain per doubling of size, given the measure", fit(m, 1)),
                           ("HAM10000 gain per SD of the measure, given size", fit(m, 0, "ham_gain")),
                           ("within variants: Spearman with ISIC gain, centred, pooled", within(m))]:
            est, lo, hi = D.boot(N, stat)
            rows.append(dict(measure=m, test=test, estimate=est, lo=lo, hi=hi))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "tests.csv", index=False)
    get = lambda m, t: T[(T.measure == m) & T.test.str.startswith(t)].iloc[0]
    size_free = lambda m: get(m, "ISIC gain per doubling").lo <= 0 <= get(m, "ISIC gain per doubling").hi
    V = []
    for m in CUES:
        w = get(m, "slope per doubling, arm E").hi < 0 and get(m, "slope per doubling, arm S").hi < 0
        c = get(m, "ISIC gain per SD").lo > 0 and size_free(m)
        V.append(dict(measure=m, name=NAMES[m], changes_with_size=bool(w), carries_size_effect=bool(c),
                      reading={(True, True): "Large sources lose this cue, and the loss accounts for the drop.",
                               (True, False): "Large sources lose this cue, but the loss does not account for the drop.",
                               (False, True): "The cue tracks the gain without weakening with size: unexpected; check "
                                              "the arms separately.",
                               (False, False): "This cue does not weaken as the source grows and does not explain "
                                               "the drop."}[w, c]))
    g = get("P", "slope per doubling, arm E").lo > 0 and get("P", "slope per doubling, arm S").lo > 0
    c = get("P", "ISIC gain per SD").hi < 0 and size_free("P")
    V.append(dict(measure="P", name=NAMES["P"], changes_with_size=bool(g), carries_size_effect=bool(c),
                  reading=("Plant detail grows with the source" if g else "Plant detail does not grow with the source")
                  + (", and it accounts for the drop." if c else ", and it does not account for the drop.")))
    V = pd.DataFrame(V)
    V.to_csv(OUT / "verdict.csv", index=False)
    if not V.carries_size_effect.any():
        overall = ("The drop is not explained by lesion attention, lesion-versus-skin separability, attribute encoding "
                   "or plant detail.")
    else:
        overall = "Accounts for the drop: " + ", ".join(V[V.carries_size_effect].name) + "."
    if g and not V[V.measure.isin(list(CUES))].changes_with_size.any():
        overall += " Larger sources add plant-specific detail rather than lose skin cues."

    cols = list(NAMES) + ["S_auroc", "isic_gain"]
    Vm = N.groupby("source")[cols].mean().reindex(VARIANTS)
    Vm.insert(0, "steps", [S13.steps(s) for s in Vm.index])
    Vm.insert(0, "images", [S1.size_n(s) for s in Vm.index])
    base = R[R.cond == "imagenet"][cols].round(4).to_string(index=False)
    txt = lambda r: f"{r.estimate:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"
    L = ["Leaves to Lesions -- stage 14: what do the stage 13 features encode? (DINO ViT-S; 66 networks; tests fixed in "
         "pilot/5_good_sources/plan_size_features.md before any run).", "",
         f"Patch sample: {len(set(idx['img']))} images, {int(idx['label'].sum())} lesion and "
         f"{int((idx['label'] == 0).sum())} skin patches. Plant probe: {keep.sum()} images in "
         f"{len(set(names[keep]))} classes with at least {MIN_CLASS} held-out images.", "",
         "ImageNet-only:\n", base, "",
         "Stage 13 variants, means over 6 seeds (L: points of lesion-specific attention; S: held-out d'; A: mean "
         "AUROC; P: balanced accuracy; ISIC gain in points):\n",
         Vm.round({m: 4 for m in cols}).to_string(), "",
         "Tests (estimate [95% bootstrap interval over seeds]):\n"]
    for m in NAMES:
        L += [f"{m}, {NAMES[m]}:"] + [f"  {r.test}: {txt(r)}" for r in T[T.measure == m].itertuples()]
    L += ["", "Pre-registered verdict:\n", V.to_string(index=False), "", "Overall: " + overall, "",
          "Per-attribute AUROC (CLS), variant means:\n",
          N.groupby("source")[[f"A_{a}" for a in S4.ATTRS]].mean().reindex(VARIANTS).round(4).to_string()]
    text = "\n".join(L)
    (OUT / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "extract", "summarize"])
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.step == "prepare":
        prepare()
    elif a.step == "extract":
        extract(a.task)
    else:
        summarize()
