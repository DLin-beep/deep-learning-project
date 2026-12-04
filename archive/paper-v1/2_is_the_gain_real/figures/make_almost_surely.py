"""Figure of how often and where PlantVillage training loses to ImageNet-only.

It shows the bad set before keeping only what helps (stage 9, e2_keep_what_helps.py), for DINO ViT-S on the
held-out ISIC 2018 test set with classifiers fitted on HAM10000 shots. The panels are:
  (a) P(a trained network's gain, averaged over m shot sets, is positive)
  (b) images hurt or helped by >= 10 points in two halves that share no run
  (c) the change per lesion class
It reads the tables of e2_almost_surely.py copied from Longleaf (results_credibility/almost_surely_*.csv, next to
this folder).

Usage:
    python archive/paper-v1/2_is_the_gain_real/figures/make_almost_surely.py   # -> figures/almost_surely.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt           # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

HERE = Path(__file__).resolve().parent
S4 = HERE.parent / "results_credibility"
TEST = "ISIC 2018 test"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SOURCES = {"plant": ("PlantVillage (38 classes)", "#2a78d6"),          # categorical slots 1-3 of the reference palette
           "plant_disease2": ("PlantVillage, healthy vs diseased", "#eb6834"),
           "food": ("Food-101 (control)", "#1baf7a")}
CLASSES = {"MEL": "Melanoma", "NV": "Nevus", "BCC": "Basal cell carcinoma", "AKIEC": "Actinic keratosis",
           "BKL": "Benign keratosis", "DF": "Dermatofibroma", "VASC": "Vascular lesion"}
MS = [1, 2, 5, 10, 20]
N_BOOT = 2000


def p_better(G, m):
    """Share of (network, split, k, block of m shot sets) whose mean gain is positive. G is [seed, split, k, draw]."""
    g = G.reshape(*G.shape[:3], G.shape[3] // m, m).mean(-1)
    return (g > 0).mean()


def convergence():
    g = pd.read_csv(S4 / "almost_surely_gains.csv")
    g = g[g.test == TEST].sort_values(["source", "seed", "split", "k", "draw"])
    out = {}
    for s in SOURCES:
        x = g[g.source == s]
        G = x.gain.values.reshape(x.seed.nunique(), x.split.nunique(), x.k.nunique(), x.draw.nunique())
        rng = np.random.RandomState(0)
        boot = []
        for _ in range(N_BOOT):
            b = G[rng.randint(0, G.shape[0], G.shape[0])][:, rng.randint(0, G.shape[1], G.shape[1])]
            boot.append([p_better(b, m) for m in MS])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        out[s] = (np.array([p_better(G, m) for m in MS]), lo, hi)
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for side, sp in ax.spines.items():
        sp.set_visible(side == "bottom")
        sp.set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def rbar(ax, y, x, h_pt=15, r_pt=3, **kw):
    """Horizontal bar from 0 to x: h_pt thick, rounded r_pt at the data end, square at the baseline."""
    inv = ax.transData.inverted()
    px = ax.figure.dpi / 72
    o, d = inv.transform((0, 0)), inv.transform((r_pt * px, h_pt * px))
    rx, h = min(abs(d[0] - o[0]), abs(x)), abs(d[1] - o[1])
    ry = min(abs(inv.transform((0, r_pt * px))[1] - o[1]), h / 2)
    s, c = (1 if x >= 0 else -1), 0.5523
    y0, y1, xb = y - h / 2, y + h / 2, x - (1 if x >= 0 else -1) * rx
    verts = [(0, y0), (xb, y0), (xb + s * c * rx, y0), (x, y0 + ry - c * ry), (x, y0 + ry), (x, y1 - ry),
             (x, y1 - ry + c * ry), (xb + s * c * rx, y1), (xb, y1), (0, y1), (0, y0)]
    codes = [MPath.MOVETO, MPath.LINETO] + [MPath.CURVE4] * 3 + [MPath.LINETO] + [MPath.CURVE4] * 3 + \
        [MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), edgecolor="none", zorder=2, **kw))
    return h


def panel_runs(ax, conv):
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s, (name, col) in SOURCES.items():
        p, lo, hi = (100 * v for v in conv[s])
        ax.fill_between(MS, lo, hi, color=col, alpha=0.10, lw=0, zorder=1)
        ax.plot(MS, p, color=col, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        ax.scatter(MS, p, s=46, color=col, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f"{p[0]:.0f}%", (MS[0], p[0]), xytext=(-8, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=8.5, color=INK2)
    ax.annotate("100%", (MS[-1], 100), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
                color=INK2)
    food = 100 * conv["food"][0][-1]
    ax.annotate(f"{food:.0f}%", (MS[-1], food), xytext=(8, 0), textcoords="offset points", va="center",
                fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks(MS, [str(m) for m in MS])
    ax.minorticks_off()
    ax.set_xlim(0.72, 28)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Shot sets averaged, per trained network", fontsize=9, color=INK2)
    ax.set_title("(a) Runs better than ImageNet-only, as shot sets\nare averaged (one run = 1 shot set)",
                 loc="left", fontsize=10, color=INK, pad=10)


def panel_images(ax, imgs):
    style(ax)
    rows = list(SOURCES)
    ax.set_xlim(-4.5, 12.5)
    ax.set_ylim(len(rows) - 0.5, -0.75)
    for i, s in enumerate(rows):
        r = imgs.loc[s]
        col = SOURCES[s][1]
        ax.text(-4.5, i - 0.15, SOURCES[s][0], fontsize=9, color=INK, va="bottom")
        for v, exp in [(-r.hurt_both, -r.hurt_expected), (r.helped_both, r.helped_expected)]:
            h = rbar(ax, i, v, facecolor=col)
            ax.plot([exp, exp], [i - 0.62 * h, i + 0.62 * h], color=INK, lw=1.4, solid_capstyle="butt", zorder=3)
            ax.annotate(f"{abs(v):.1f}%", (v, i), xytext=(6 if v > 0 else -6, 0), textcoords="offset points",
                        ha="left" if v > 0 else "right", va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.set_yticks([])
    ax.set_xticks([-4, -2, 0, 2, 4, 6, 8, 10, 12], ["4%", "2%", "0", "2%", "4%", "6%", "8%", "10%", "12%"])
    ax.text(-0.25, -0.7, "← hurt", fontsize=8.5, color=INK2, ha="right", va="center")
    ax.text(0.25, -0.7, "helped →", fontsize=8.5, color=INK2, ha="left", va="center")
    ax.set_xlabel("Test images moved ≥ 10 points in both halves\n(black tick: rate expected by chance)",
                  fontsize=9, color=INK2)
    ax.set_title("(b) Images hurt or helped reproducibly,\nin two halves that share no run", loc="left",
                 fontsize=10, color=INK, pad=10)


def panel_classes(ax, cls):
    style(ax)
    names = list(CLASSES)
    off = dict(zip(SOURCES, [-0.24, 0.0, 0.24]))
    for s, (_, col) in SOURCES.items():
        for i, c in enumerate(names):
            r = cls.loc[(s, c)]
            y = i + off[s]
            ax.plot([r.lo, r.hi], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([r.change], [y], s=40, color=col, edgecolor=SURFACE, linewidth=2, zorder=3)
            if c == "MEL" and s != "plant_disease2":
                ax.annotate(f"{r.change:+.1f}", (r.hi if s == "plant" else r.lo, y),
                            xytext=(6 if s == "plant" else -6, 0), textcoords="offset points",
                            ha="left" if s == "plant" else "right", va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    n = cls.xs("plant").images
    ax.set_yticks(range(len(names)), [f"{CLASSES[c]} ({n[c]})" for c in names], fontsize=9, color=INK)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel("Change in per-image accuracy (points, 95% CI)", fontsize=9, color=INK2)
    ax.set_title("(c) Change per lesion class (test images per class):\nno class loses with PlantVillage",
                 loc="left", fontsize=10, color=INK, pad=10)


def main():
    conv = convergence()
    imgs = pd.read_csv(S4 / "almost_surely_images.csv").query("test == @TEST").set_index("source")
    cls = pd.read_csv(S4 / "almost_surely_classes.csv").query("test == @TEST").set_index(["source", "cls"])
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), facecolor=SURFACE,
                             gridspec_kw=dict(width_ratios=[1, 1.05, 1.1], wspace=0.5))
    panel_runs(axes[0], conv)
    panel_images(axes[1], imgs)
    panel_classes(axes[2], cls)
    handles = [plt.Line2D([], [], marker="o", color=c, lw=2, markersize=6, label=n) for n, c in SOURCES.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=9, frameon=False,
               labelcolor=INK, handlelength=1.6, columnspacing=1.8)
    fig.suptitle("The bad set before Stage 9: how often and where PlantVillage loses to ImageNet-only. DINO ViT-S, "
                 "untouched ISIC 2018 test set "
                 "(classifiers fitted on HAM10000 shots; 6 trained networks per source)",
                 x=0.01, y=1.04, ha="left", fontsize=10, color=INK2)
    fig.savefig(HERE / "almost_surely.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", HERE / "almost_surely.png")


if __name__ == "__main__":
    main()
