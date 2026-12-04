"""Draw the paper's four figures from the result tables in the repository; nothing is recomputed.
  overview.pdf  the study design (no data)
  screen.pdf    the screen's 48 gains (Table 1's numbers) and gain against attribute distance
  task.pdf      gains on ISIC 2018 by source and label, with lesion-level 95% CIs
  narrow.pdf    the gain against labels per class, across targets, and on BSCD-FSL after fine-tuning
The look follows the group's slide deck (UNC navy and Carolina blue, light-blue cards, flat bars with whiskers).
Every plotted number is printed, so it can be checked against the text.
Run from anywhere: python3 figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SCREEN = ROOT / "archive/paper-v1/1_screen/results_screen"
LESION = ROOT / "pilot/17_lesion_intervals/results_lesion_intervals/intervals.csv"
FROZEN_K = ROOT / "archive/paper-v1/2_is_the_gain_real/results_credibility/almost_surely_gains.csv"
TARGETS = ROOT / "pilot/15_pointing/results_pointing/gains.csv"          # B1 - B0: healthy-vs-diseased DINO ViT-S
BCN = ROOT / "archive/paper-v1/9_reweighting/results_linear_stand_in/gains.csv"
BENCH = ROOT / "pilot/16_adaptation/results_adaptation/protocol_a.csv"

# Colors from the slide deck: UNC navy, Carolina blue, slate for identity labels, pink for losses.
NAVY, BLUE, SLATE, PINK = "#13294B", "#4B9CD3", "#4F758B", "#EF446F"
TEXT, BODY, MUTED = "#151515", "#555F68", "#707070"      # labels, notes, axis text
CARD, ARROW, GRAYBAR = "#EDF4FA", "#9AA3AB", "#BCC4CB"   # step cards, arrows, bars for "not skin" or "fine-tuned"
BLUE_TINT, GRAY_TINT = "#A5CDE9", "#DDE2E6"              # the same two hues, lighter, for a second series
GRID, BASE, WHISKER = "#E4E8EB", "#9AA3AB", "#2F353A"
DIVERGING = ["#B5173F", "#EF446F", "#F48CA5", "#F9C6D3", "#FCE6EC", "#F3F5F7",
             "#DDEBF6", "#B8D8EE", "#83BBE2", "#4B9CD3", "#2A6C9C"]   # loss <- neutral -> gain
WIDTH = 5.5                                                          # NeurIPS text width, inches

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],      # the deck uses Calibri, which this machine lacks
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.8,
    "text.color": TEXT,
    "axes.labelcolor": BODY,
    "axes.edgecolor": BASE,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def fmt(x, lo=None, hi=None):
    s = f"{x:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0")
    if lo is None:
        return s.replace("-", "−")
    b = lambda v: f"{v:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0")
    return f"{s} [{b(lo)}, {b(hi)}]".replace("-", "−")


signed = FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+g}".replace("-", "−"))


def title(ax, letter, text, **kw):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=8, color=NAVY, fontweight="bold", pad=4, **kw)


def zero(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color=BASE, lw=0.7, zorder=2)


def whisker(ax, x, y, lo, hi, horizontal=True):
    if horizontal:
        ax.errorbar([x], [y], xerr=[[x - lo], [hi - x]], fmt="none", ecolor=WHISKER, elinewidth=0.6,
                    capsize=1.6, capthick=0.6, zorder=4)
    else:
        ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="none", ecolor=WHISKER, elinewidth=0.6,
                    capsize=1.6, capthick=0.6, zorder=4)


# ---------------------------------------------------------------- Figure 1: the design, as on the method slide
def overview():
    fig, ax = plt.subplots(figsize=(WIDTH, 1.3))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    steps = [
        ("ImageNet backbone", "ResNet-50 and ViT-S/16,\nsupervised and\nself-supervised (DINO)", BLUE),
        ("Short source training", "840 steps on 5,400 images,\nthe same recipe for\nevery source", BLUE),
        ("Freeze, then few-shot", "a linear classifier on\nk = 5, 20, or 50 labeled\nimages per class", BLUE),
        ("Transfer gain", "change in balanced accuracy\nover the same network\nwithout the source", NAVY),
    ]
    gap = 3.0
    w = (100 - 3 * gap) / 4
    y0, y1 = 10.2, 30.0
    for i, (head, sub, dot) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, y1 - y0, boxstyle="round,pad=0,rounding_size=1.1",
                                    fc=CARD, ec="none"))
        ax.scatter([x + 3.0], [y1 - 3.6], s=58, color=dot, zorder=3, linewidths=0)
        ax.text(x + 3.0, y1 - 3.65, str(i + 1), ha="center", va="center", fontsize=6.3, color="white",
                fontweight="bold", zorder=4)
        ax.text(x + 1.9, y1 - 8.4, head, ha="left", va="center", fontsize=7.2, color=TEXT, fontweight="bold")
        ax.text(x + 1.9, y1 - 10.9, sub, ha="left", va="top", fontsize=6.1, color=BODY, linespacing=1.15)
        if i:
            ax.scatter([x - gap / 2], [(y0 + y1) / 2], marker=">", s=16, color=ARROW, linewidths=0)
    columns = [
        ("SOURCES", "PlantVillage leaves · Food-101 ·\nhistopathology · textures (DTD)"),
        ("TARGETS", "skin (HAM10000 → ISIC 2018, BCN20000)\nretina (DDR) · chest X-ray · BSCD-FSL"),
        ("RIGOR", "20 shot draws × 5 splits × 3–6 seeds\nbootstrap CIs · 5 pre-registered claims"),
    ]
    for j, (head, body) in enumerate(columns):
        x = j * 35.0
        ax.text(x + 0.3, 7.6, head, ha="left", va="center", fontsize=5.6, color=BLUE, fontweight="bold")
        ax.text(x + 0.3, 5.6, body, ha="left", va="top", fontsize=6.1, color=TEXT, linespacing=1.2)
    fig.savefig(OUT / "overview.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2: the screen
BACKBONES = [("rn50_sup", "ResNet-50"), ("rn50_dino", "DINO ResNet-50"), ("vits_sup", "ViT-S"), ("vits_dino", "DINO ViT-S")]
SCREEN_TARGETS = [("ham", "HAM10000"), ("ddr", "DDR"), ("cxr", "ChestX-ray14")]
SOURCES = [("plant", "Plants"), ("food", "Food"), ("histo", "Histopath."), ("dtd", "DTD")]


def screen():
    g = pd.read_csv(SCREEN / "gains.csv")
    g = g[(g.k.astype(str) == "mean") & (g.readout == "best") & (g.b == "imagenet")].set_index(["backbone", "target", "a"])
    attr = json.load(open(SCREEN / "attributes.json"))["attr"]
    cmap = LinearSegmentedColormap.from_list("gain", DIVERGING)
    vmax = 2.5

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.25), gridspec_kw=dict(width_ratios=[1.0, 1.08], wspace=0.42))
    # (a) heatmap: rows backbone x target, a gap between backbones
    rows, labels, groups = [], [], []
    for bi, (b, bname) in enumerate(BACKBONES):
        for t, tname in SCREEN_TARGETS:
            rows.append((b, t))
            labels.append(tname)
        groups.append((bi, bname))
    y = 0.0
    ypos = []
    for i, _ in enumerate(rows):
        if i and i % 3 == 0:
            y += 0.35
        ypos.append(y)
        y += 1.0
    print("Figure 2a (screen gains, mean over k, best readout; bold = CI excludes zero):")
    for i, (b, t) in enumerate(rows):
        cells = []
        for j, (a, _) in enumerate(SOURCES):
            r = g.loc[(b, t, a)]
            c = cmap(0.5 + max(-1, min(1, r.gain / vmax)) / 2)
            ax.add_patch(plt.Rectangle((j + 0.04, ypos[i] + 0.04), 0.92, 0.92, fc=c, ec="none"))
            lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            sig = r.lo > 0 or r.hi < 0
            ax.text(j + 0.5, ypos[i] + 0.5, fmt(r.gain), ha="center", va="center", fontsize=6.4,
                    color="white" if lum < 0.5 else TEXT, fontweight="bold" if sig else "normal")
            cells.append(f"{fmt(r.gain)}{'*' if sig else ''}")
        print(f"   {b:10s} {t:4s} " + "  ".join(f"{c:>6s}" for c in cells))
    ax.set_xlim(0, len(SOURCES))
    ax.set_ylim(ypos[-1] + 1, 0)
    ax.set_xticks([j + 0.5 for j in range(len(SOURCES))], [s for _, s in SOURCES])
    ax.xaxis.tick_top()
    ax.set_yticks([p + 0.5 for p in ypos], labels)
    ax.tick_params(length=0, pad=2)
    ax.tick_params(axis="x", colors=TEXT)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    for bi, bname in groups:
        mid = (ypos[3 * bi] + ypos[3 * bi + 2] + 1) / 2
        ax.text(-1.62, mid, bname, ha="right", va="center", fontsize=7, color=NAVY, fontweight="bold")
    ax.set_title("(a) Gain over ImageNet (points)", loc="left", fontsize=8, color=NAVY, fontweight="bold",
                 pad=14, x=-0.66)

    # (b) gain against attribute distance, one dot per backbone x source x target
    print("Figure 2b (attribute distance with colour, gain):")
    xs, ys = [], []
    for b, _ in BACKBONES:
        for t, _ in SCREEN_TARGETS:
            for a, _ in SOURCES:
                xs.append(attr[a][t])
                ys.append(g.loc[(b, t, a)].gain)
    bx.scatter(xs, ys, s=13, color=ARROW, edgecolor="white", linewidth=0.5, zorder=3)
    hx, hy = attr["plant"]["ham"], g.loc[("vits_dino", "ham", "plant")].gain
    blx, bly = attr["plant_blur"]["ham"], g.loc[("vits_dino", "ham", "plant_blur")].gain
    bx.scatter([hx], [hy], s=24, color=BLUE, edgecolor="white", linewidth=0.6, zorder=4)
    bx.scatter([blx], [bly], s=22, facecolor="white", edgecolor=BLUE, linewidth=1.1, zorder=4)
    print(f"   plants -> HAM10000, DINO ViT-S: distance {hx:.1f}, gain {hy:+.2f}; blurred: {blx:.1f}, {bly:+.2f}")
    bx.annotate("DINO ViT-S, plants → HAM10000", (hx, hy), xytext=(4, 2.6), fontsize=6.4,
                color=TEXT, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=ARROW, lw=0.5,
                                                                     shrinkA=1, shrinkB=3))
    bx.annotate("blurred plants:\nfarther, same gain", (blx, bly), xytext=(92, 1.35), fontsize=6.4,
                color=BODY, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=ARROW, lw=0.5,
                                                                     shrinkA=1, shrinkB=3))
    zero(bx)
    bx.grid(axis="y", color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    bx.yaxis.set_major_formatter(signed)
    bx.tick_params(axis="y", colors=MUTED)
    bx.set_xlabel("Attribute distance to the target")
    bx.set_ylabel("Transfer gain (points)")
    bx.set_xlim(0, 175)
    bx.set_ylim(-2.7, 2.95)
    title(bx, "b", "Distance does not predict the gain")
    fig.savefig(OUT / "screen.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3: what carries the gain
TASK_ROWS = [  # group, label, id in intervals.csv, abnormality label?
    ("Same PlantVillage images, different labels", "healthy vs. diseased", "t3_disease2", True),
    (None, "38 species-and-disease classes", "t3_plant", True),
    (None, "species only", "t3_species", False),
    ("PlantVillage with one property removed", "no colour (grayscale)", "t3_gray", True),
    (None, "no fine dots or specks (blurred)", "t3_blur", True),
    (None, "no leaf layout (tile-shuffled)", "t3_shuf", True),
    ("Other sources", "defects on products (VisA)", "visa", True),
    (None, "VisA cropped to the object", "visa_crop", True),
    (None, "VisA by object type", "visa_object", False),
    (None, "second leaf dataset", "leaf", True),
    (None, "second leaf dataset, cropped", "leaf_crop", True),
    (None, "objects on black (COIL-100)", "t3_coil", False),
    (None, "food dishes (Food-101)", "t3_food", False),
    ("Synthetic lesions", "on healthy leaves and objects", "pairs_synth", True),
]


def task():
    I = pd.read_csv(LESION).set_index("id")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.42))
    fig.subplots_adjust(left=0.34, right=0.80)
    step = 0.8
    y, ticks, labels, heads = 0.0, [], [], []
    print("Figure 3 (ISIC 2018, lesion-level 95% CI):")
    for group, label, rid, abnormal in TASK_ROWS:
        if group:
            if ticks:
                y += 0.35
            heads.append((y, group))
            y += step
        r = I.loc[rid]
        ax.barh([y], [r.gain], height=0.6, color=BLUE if abnormal else SLATE, zorder=3)
        whisker(ax, r.gain, y, r.lo, r.hi)
        ax.text(5.55, y, fmt(r.gain, r.lo, r.hi), ha="left", va="center", fontsize=6.6, color=BODY)
        ticks.append(y)
        labels.append(label)
        print(f"   {rid:12s} {fmt(r.gain, r.lo, r.hi)}")
        y += step
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.4, -0.55)
    ax.set_xlim(-1.5, 5.4)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.xaxis.set_major_formatter(signed)
    ax.tick_params(axis="y", length=0, pad=3)
    fig.canvas.draw()                                   # group headings start where the longest row label starts
    left = min(t.get_window_extent().x0 for t in ax.get_yticklabels())
    x_head = ax.transAxes.inverted().transform((left, 0))[0]
    for yy, group in heads:
        ax.text(x_head, yy, group, ha="left", va="center", fontsize=7, color=NAVY, fontweight="bold",
                transform=ax.get_yaxis_transform())
    ax.spines["left"].set_visible(False)
    zero(ax, horizontal=False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Gain over ImageNet on the held-out ISIC 2018 test set (points, 95% CI)")
    ax.text(5.55, -0.45, "gain [95% CI]", ha="left", va="center", fontsize=6.6, color=MUTED)
    ax.legend(handles=[Patch(color=BLUE, label="labels mark an abnormality"),
                       Patch(color=SLATE, label="labels mark identity, or nothing is wrong")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handlelength=1.0,
              handleheight=0.8, handletextpad=0.4, columnspacing=1.4, borderaxespad=0.3)
    fig.savefig(OUT / "task.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 4: how narrow
def narrow():
    I = pd.read_csv(LESION).set_index("id")
    fz = pd.read_csv(FROZEN_K)
    fz = fz[(fz.test == "ISIC 2018 test") & (fz.source == "plant_disease2")].groupby("k").gain.mean()
    P = pd.read_csv(TARGETS)
    P = P[P.comparison == "B1 - B0"].set_index("test")
    S = pd.read_csv(BCN).set_index(["comparison", "test"])
    bcn = S.loc[("plant_disease2 - imagenet", "BCN20000")]
    A = pd.read_csv(BENCH)
    A = A[A.method == "ft"].set_index(["target", "shot"])

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.98), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0], wspace=0.95))
    # (a) labels per class: frozen bars in blue, fine-tuned bars in gray, as on the slide
    ax = axes[0]
    frozen_k = (5, 20, 50)
    fy = [fz[k] for k in frozen_k]
    rows = [I.loc[r] for r in ("ft_20", "ft_100", "ft_all")]
    fx = [0, 1, 2]
    tx = [3.5, 4.5, 5.5]
    ax.bar(fx, fy, width=0.72, color=BLUE, zorder=3)
    ax.bar(tx, [r.gain for r in rows], width=0.72, color=GRAYBAR, zorder=3)
    for x, v in zip(fx, fy):
        ax.text(x, v + 0.25, fmt(v), ha="center", va="bottom", fontsize=5.8, color=TEXT)
    for x, r in zip(tx, rows):
        whisker(ax, x, r.gain, r.lo, r.hi, horizontal=False)
    zero(ax)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xticks(fx + tx, ["5", "20", "50", "20", "100", "all"])
    ax.tick_params(axis="x", length=0, colors=TEXT, labelsize=6.2, pad=2)
    ax.legend(handles=[Patch(color=BLUE, label="frozen"), Patch(color=GRAYBAR, label="fine-tuned (n.s.)")],
              loc="upper right", frameon=False, handlelength=1.0, handleheight=0.8, handletextpad=0.4,
              borderaxespad=0.1, fontsize=6.2)
    ax.set_xlabel("Labels per class")
    ax.set_ylabel("Gain on ISIC (points)")
    ax.yaxis.set_major_formatter(signed)
    ax.tick_params(axis="y", colors=MUTED)
    ax.set_ylim(-5.2, 8.6)
    ax.set_xlim(-0.6, 6.1)
    title(ax, "a", "Fewer labels, larger gain")
    print("Figure 4a: frozen", {k: round(float(v), 2) for k, v in zip(frozen_k, fy)},
          "| fine-tuned", [fmt(r.gain, r.lo, r.hi) for r in rows])

    # (b) targets, frozen: skin against other organs
    ax = axes[1]
    targ = [("ISIC 2018", P.loc["ISIC 2018 test"], True), ("HAM10000", P.loc["HAM10000"], True),
            ("BCN20000", bcn, True), ("PAD-UFES-20", P.loc["PAD-UFES-20"], True), ("HIBA", P.loc["HIBA"], True),
            ("retina (DDR)", P.loc["DDR"], False), ("endoscopy", P.loc["HyperKvasir"], False)]
    print("Figure 4b:", [(n, fmt(r.gain, r.lo, r.hi)) for n, r, _ in targ])
    for i, (name, r, skin) in enumerate(targ):
        ax.barh([i], [r.gain], height=0.62, color=BLUE if skin else GRAYBAR, zorder=3)
        whisker(ax, r.gain, i, r.lo, r.hi)
    ax.set_yticks(range(len(targ)), [n for n, _, _ in targ])
    ax.set_ylim(len(targ) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    zero(ax, horizontal=False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(-1.0, 5.2)
    ax.xaxis.set_major_formatter(signed)
    ax.set_xlabel("Gain (points, 95% CI)")
    title(ax, "b", "Skin, not other organs")

    # (c) BSCD-FSL after full fine-tuning, 1 and 5 shots
    ax = axes[2]
    bench = [("ISIC", "isic", True), ("ChestX", "chestx", False), ("EuroSAT", "eurosat", False),
             ("CropDisease", "cropdisease", False)]
    print("Figure 4c (full fine-tuning):")
    for i, (name, t, skin) in enumerate(bench):
        for shot, dy, tint in ((1, -0.19, True), (5, 0.19, False)):
            r = A.loc[(t, shot)]
            c = (BLUE_TINT if tint else BLUE) if skin else (GRAY_TINT if tint else GRAYBAR)
            ax.barh([i + dy], [r.gain], height=0.36, color=c, zorder=3)
            whisker(ax, r.gain, i + dy, r.gain_lo, r.gain_hi)
            print(f"   {name:11s} {shot} shot  {r.gain:+.2f} [{r.gain_lo:+.2f}, {r.gain_hi:+.2f}]")
    ax.set_yticks(range(len(bench)), [n for n, _, _ in bench])
    ax.set_ylim(len(bench) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    zero(ax, horizontal=False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(-6.0, 2.0)
    ax.xaxis.set_major_formatter(signed)
    ax.set_xlabel("Gain (accuracy points, 95% CI)")
    ax.legend(handles=[Patch(color=GRAY_TINT, label="1 shot"), Patch(color=GRAYBAR, label="5 shots")],
              loc="upper left", frameon=False, handlelength=1.0, handleheight=0.8, handletextpad=0.4,
              borderaxespad=0.1)
    title(ax, "c", "Fine-tuned on BSCD-FSL")
    fig.savefig(OUT / "narrow.pdf")
    plt.close(fig)


if __name__ == "__main__":
    overview()
    screen()
    task()
    narrow()
    print("written:", ", ".join(p.name for p in sorted(OUT.glob("*.pdf"))))
