"""Does plant training help the stronger networks on other organs, and on which tasks?

The tests and decision rules were fixed before any run. Nothing is
trained here. DINOv2 ViT-B, CLIP ViT-L and MONET are tested frozen at 224 px, as they come and after PlantVillage
(38 classes, 5,400 images, 6 seeds). The PlantVillage networks come from the stronger-model comparison
(e7_stronger_networks.py) and the CLIP/MONET test (e7_clip_monet_plants.py).
Targets: Curated BUSI breast ultrasound, HyperKvasir endoscopy (6 classes), ChestX-ray14 (7 classes), DDR grades 0-4.
Steps (SLURM jobs in longleaf/6_other_targets/other_organs_stronger_networks/):
  features --net i     one network's features on the four targets (GPU; i in 0-2)
  evaluate --target i  correctness of every network on one target (CPU; i in 0-3)
  summarize            -> pilot/out_s27/summary.txt (CPU)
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
import e2_credibility as S4      # noqa: E402
import e7_stronger_networks as S22    # noqa: E402

OUT = P.ROOT / "pilot" / "out_s27"
SEEDS = S22.SEEDS
NETS = ["vitb_dinov2", "vitl_clip", "vitl_monet"]
NAMES = {"vitb_dinov2": "DINOv2 ViT-B", "vitl_clip": "CLIP ViT-L", "vitl_monet": "MONET"}
TARGETS = {"busi_curated": ("Breast ultrasound", [5, 20]), "hyperkvasir6": ("Endoscopy", [5, 20]),
           "cxr": ("Chest X-rays", [5, 20, 50]), "ddr": ("Retinal grading", [5, 20, 50])}
LESION = {"busi_curated": ["benign", "malignant"], "hyperkvasir6": ["polyps", "esophagitis", "ulcerative-colitis"],
          "cxr": ["Mass", "Nodule"]}


def conds():
    return ["imagenet"] + [f"plant_s{t}" for t in SEEDS]


def classes(t):
    if t == "cxr":
        return S1.CXR_CLASSES
    if t == "ddr":
        return [f"grade {g}" for g in range(5)]
    return json.load(open(P.ROOT / "pilot" / "out_s16" / f"{t}_classes.json"))


def index(t):
    return pd.read_csv((S1.OUT if t in S1.TARGETS else S4.OUT) / "cache" / f"{t}_index.csv")


def features(b):
    for t in TARGETS:
        S4.extract_conditions(b, t, conds())


def evaluate(t):
    """Correctness at the readout chosen on validation, as in e7_stronger_networks.skin(), for any target."""
    from joblib import Parallel, delayed
    OUT.mkdir(parents=True, exist_ok=True)
    tab = index(t)
    y, g = tab.y.values, tab.group.values
    nc, ks = int(y.max()) + 1, TARGETS[t][1]
    S1.KS = ks                                       # make_splits draws shots for the module's k values
    splits = S1.make_splits(y, g, nc)
    jobs = [(b, c, r) for b in NETS for c in conds() for r in S1.readouts(b)]
    out = Parallel(n_jobs=S1.cpus(), verbose=2)(
        delayed(S1._eval_job)(S4.target_dir(b, t) / f"feats_{c}.npz", b, c, r, splits, y, nc, ks) for b, c, r in jobs)
    res = {}
    for (b, c, r), (_, rr) in zip(jobs, out):
        res.setdefault((b, c), {}).update(rr)
    yte = {sp: y[splits[sp]["te"]] for sp in S1.SPLITS}
    arr = {}
    for (b, c), S in res.items():
        for sp, k in itertools.product(S1.SPLITS, ks):
            r = max(S1.readouts(b), key=lambda r: S[f"{r}|{sp}|{k}|val_ba"].mean())
            arr[f"{b}|{c}|{sp}|{k}"] = S[f"{r}|{sp}|{k}|test_pred"] == yte[sp][None]
    np.savez_compressed(OUT / f"correct_{t}.npz", **arr, **{f"y|{sp}": yte[sp] for sp in S1.SPLITS},
                        **{f"g|{sp}": pd.factorize(g[splits[sp]["te"]])[0] for sp in S1.SPLITS})


class Contrast(S4.BootS):
    """The hierarchical bootstrap of a weighted sum of per-class recall changes (coef per class) instead of their mean.
    It gives a class group's gain, or one group's gain minus another's."""
    def __init__(self, yte, gidx, nc, seeds, coef):
        super().__init__(yte, gidx, nc, seeds)
        self.coef = np.asarray(coef, float)
        self.use = np.flatnonzero(self.coef)

    def ba(self, cbar, sp):
        yy = self.yte[sp]
        return float(sum(self.coef[c] * cbar[yy == c].mean() for c in self.use))

    def gain(self, diff):
        nt, ns = len(self.seeds), len(S1.SPLITS)
        G = np.empty((self.n_boot, nt, ns))
        cells = []
        for ti, t in enumerate(self.seeds):
            for si, sp in enumerate(S1.SPLITS):
                d = diff(t, sp)
                cells.append(self.ba(d, sp))
                with np.errstate(invalid="ignore", divide="ignore"):
                    per = np.einsum("in,nc->ic", self.w[sp] * d, self.Yoh[sp]) / self.den[sp]
                G[:, ti, si] = per[:, self.use] @ self.coef[self.use]
        gm = G.mean((1, 2), keepdims=True)
        rt, cs = G.mean(2, keepdims=True) - gm, G.mean(1, keepdims=True) - gm
        G = G + (np.sqrt(nt / (nt - 1)) - 1) * rt + (np.sqrt(ns / (ns - 1)) - 1) * cs
        bs = np.einsum("it,its,is->i", self.Ct, G, self.Cs) / (nt * ns)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return float(np.mean(cells)), float(lo), float(hi), cells


def _txt(g, lo, hi, cells=None):
    s = f"{100 * g:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
    return s + (f" {sum(x > 0 for x in cells)}/{len(cells)}" if cells is not None else "")


def summarize():
    overall, groups, perclass = [], [], []
    for t, (label, ks) in TARGETS.items():
        Z = np.load(OUT / f"correct_{t}.npz")
        yt = {sp: Z[f"y|{sp}"] for sp in S1.SPLITS}
        gi = {sp: Z[f"g|{sp}"] for sp in S1.SPLITS}
        names = classes(t)
        nc = len(names)
        C = {(b, c): {(sp, k): Z[f"{b}|{c}|{sp}|{k}"] for sp in S1.SPLITS for k in ks} for b in NETS for c in conds()}
        Bx = S4.BootS(yt, gi, nc, SEEDS)
        les = [names.index(n) for n in LESION.get(t, [])]
        oth = [c for c in range(nc) if c not in les]
        coefs = {}
        if les:
            lv, ov = np.zeros(nc), np.zeros(nc)
            lv[les], ov[oth] = 1 / len(les), 1 / len(oth)
            coefs = {"lesion classes": lv, "other classes": ov, "lesion minus other": lv - ov}
        boots = {name: Contrast(yt, gi, nc, SEEDS, v) for name, v in coefs.items()}
        for b in NETS:
            a, i = (b, "plant"), (b, "imagenet")
            r = S22._cmp(Bx, C, a, i, ks)
            overall.append(dict(target=label, network=NAMES[b], imagenet=S22._ba(C, i, yt, nc, ks),
                                plant=S22._ba(C, a, yt, nc, ks), **r))

            def diff(t_, sp, a=a, i=i):
                return np.mean([S22._get(C, a, t_, sp, k).mean(0) - S22._get(C, i, t_, sp, k).mean(0) for k in ks], 0)

            for c, n in enumerate(names):
                perclass.append(dict(target=label, network=NAMES[b], cls=n, lesion=n in LESION.get(t, []),
                                     gain=100 * np.mean([diff(t_, sp)[yt[sp] == c].mean() for t_ in SEEDS
                                                         for sp in S1.SPLITS])))
            for name, B in boots.items():
                g, lo, hi, cells = B.gain(diff)
                groups.append(dict(target=label, network=NAMES[b], group=name, gain=100 * g, lo=100 * lo, hi=100 * hi,
                                   cells=f"{sum(x > 0 for x in cells)}/{len(cells)}"))
    overall, groups, perclass = pd.DataFrame(overall), pd.DataFrame(groups), pd.DataFrame(perclass)
    sel = lambda df, **kw: df[np.logical_and.reduce([df[k] == v for k, v in kw.items()])]
    g1 = int((sel(overall, target="Breast ultrasound").lo > 0).sum())
    g2 = int((sel(groups, target="Endoscopy", group="lesion minus other").lo > 0).sum())
    g3 = int((sel(groups, target="Chest X-rays", group="lesion minus other").lo > 0).sum())
    g4 = bool((sel(overall, target="Retinal grading").gain < 1.0).all())
    rules = pd.DataFrame([
        dict(rule="G1", test="Plant training beats ImageNet-only on breast ultrasound (networks)", count=g1,
             holds=g1 >= 2),
        dict(rule="G2", test="Endoscopy: lesion classes gain more than landmarks (networks)", count=g2, holds=g2 >= 2),
        dict(rule="G3", test="Chest X-rays: masses and nodules gain more than the rest (networks)", count=g3,
             holds=g3 >= 2),
        dict(rule="G4", test="Retinal grading: every network's gain below +1 point", count=None, holds=g4)])
    h = dict(zip(rules.rule, rules.holds))
    n_focal = sum(h[r] for r in ["G1", "G2", "G3"])
    reading = ("The gain reaches beyond skin to focal-lesion tasks, and which tasks qualify can be told in advance from "
               "the task." if n_focal == 3 else
               "The skin-only limit holds even for the strongest networks." if n_focal == 0 else
               "The gain reaches some focal-lesion tasks: " +
               ", ".join(t for r, t in [("G1", "breast ultrasound"), ("G2", "endoscopy lesions"),
                                       ("G3", "chest X-ray masses and nodules")] if h[r]) + ".")
    if not h["G4"]:
        reading += " A network gains on diffuse retinal grading, which the explanation does not predict."
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("overall", overall), ("groups", groups), ("perclass", perclass), ("verdict", rules)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
    overall["txt"] = [_txt(x.gain / 100, x.lo / 100, x.hi / 100) + f" {x.cells}" for x in overall.itertuples()]
    groups["txt"] = [_txt(x.gain / 100, x.lo / 100, x.hi / 100) + f" {x.cells}" for x in groups.itertuples()]
    order = [v[0] for v in TARGETS.values()]
    L = ["Leaves to Lesions -- stronger networks on other organs (no training; tests fixed in pilot/6_other_targets/plan_other_organs_stronger_networks.md "
         "before any run).", "",
         "Balanced accuracy (%), ImageNet-only -> after PlantVillage, mean over k (ultrasound and endoscopy k = 5/20; "
         "chest X-rays and retinal grading k = 5/20/50):\n",
         overall.assign(levels=[f"{x.imagenet:.1f} -> {x.plant:.1f}" for x in overall.itertuples()])
         .pivot(index="network", columns="target", values="levels").reindex([NAMES[b] for b in NETS])[order]
         .to_string(), "",
         "Gain from plant training in points (95% CI, seed x split cells positive):\n",
         overall.pivot(index="network", columns="target", values="txt").reindex([NAMES[b] for b in NETS])[order]
         .to_string(), "",
         "Class groups: mean recall change over the lesion classes, over the other classes, and their difference:\n",
         groups.pivot(index=["target", "group"], columns="network", values="txt")[[NAMES[b] for b in NETS]]
         .to_string(), "",
         "Recall change per class (points; lesion classes marked *):\n",
         perclass.assign(cls=[f"{x.cls}{' *' if x.lesion else ''}" for x in perclass.itertuples()])
         .pivot_table(index=["target", "cls"], columns="network", values="gain", sort=False)[[NAMES[b] for b in NETS]]
         .round(1).to_string(), "",
         "Pre-registered predictions:\n", rules.set_index("rule").to_string(), "",
         "Reading: " + reading]
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["features", "evaluate", "summarize"])
    ap.add_argument("--net", type=int)
    ap.add_argument("--target", type=int)
    a = ap.parse_args()
    if a.step == "features":
        features(NETS[a.net])
    elif a.step == "evaluate":
        evaluate(list(TARGETS)[a.target])
    else:
        summarize()
