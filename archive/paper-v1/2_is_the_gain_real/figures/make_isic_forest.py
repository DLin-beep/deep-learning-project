"""Figure of the gains on the held-out ISIC 2018 test set.

Few-shot classifiers are trained on HAM10000 shots, at the best readout. Gains are the mean over k = 5/20/50, with
95% CIs. The left panel shows DINO ViT-S with every source and control, and the right panel PlantVillage by
backbone. It reads the tables copied from Longleaf (results_credibility and results_second_dino, next to this
folder).

Usage:
    python archive/paper-v1/2_is_the_gain_real/figures/make_isic_forest.py   # -> figures/isic_forest.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd              # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # categorical slots 1-3 of the reference palette

LABELS = {  # family -> (row label, group)
    "plant_disease2": ("PlantVillage, healthy-vs-diseased labels", "kept"),
    "plant_grid": ("PlantVillage + tile borders", "kept"),
    "plant": ("PlantVillage (38 species × disease classes)", "kept"),
    "plant_gray": ("PlantVillage, grayscale", "kept"),
    "plant_blur": ("PlantVillage, blurred (no fine spots)", "kept"),
    "plant_gridshuf": ("PlantVillage + tile borders, tiles shuffled", "removed"),
    "plant_shuf": ("PlantVillage, tiles shuffled", "removed"),
    "plant_species": ("PlantVillage, species labels only", "removed"),
    "coil": ("COIL-100 (isolated objects on black)", "other"),
    "food": ("Food-101", "other"),
    "dtd": ("DTD textures", "other"),
    "histo": ("NCT-CRC histopathology", "other"),
}
GROUPS = {"kept": ("Disease task on intact leaves", BLUE),
          "removed": ("Disease labels or leaf layout removed", ORANGE),
          "other": ("Other sources", AQUA)}
BACKBONES = [("rn50_sup", "ResNet-50, supervised"), ("rn50_dino", "ResNet-50, DINO"), ("vits_sup", "ViT-S, supervised"),
             ("vitb_dino", "ViT-B, DINO"), ("vits_dino", "ViT-S, DINO"), ("vits_dinov2", "ViT-S/14, DINOv2")]


def load():
    e = pd.read_csv(EXP / "results_credibility" / "external.csv")
    e = e[(e["mode"] == "best") & (e.k == "mean") & (e.family != "imagenet")]
    left = e[(e.backbone == "vits_dino") & e.family.isin(LABELS)].copy()
    right = e[e.family == "plant"][["backbone", "gain", "lo", "hi", "seeds"]]
    s = pd.read_csv(EXP / "results_second_dino" / "external.csv")
    s = s[(s.readout == "best") & (s.comparison == "plant - imagenet")]
    right = pd.concat([right, pd.DataFrame(dict(backbone=["vitb_dino"], gain=s.gain.values, lo=s.lo.values,
                                                hi=s.hi.values, seeds=[3]))])
    v2 = pd.read_csv(EXP / "results_credibility" / "object_control_vits_dinov2_6seeds.csv")    # 6 seeds
    v2 = v2[(v2.comparison == "plant - imagenet") & (v2.test == "ISIC 2018 test")]
    right = pd.concat([right, pd.DataFrame(dict(backbone=["vits_dinov2"], gain=v2.gain.values, lo=v2.lo.values,
                                                hi=v2.hi.values, seeds=[6]))])
    return left.sort_values("gain"), right.set_index("backbone").loc[[b for b, _ in BACKBONES]].reset_index()


def forest(ax, rows, labels, colors, seeds):
    for i, (r, lab, col, sd) in enumerate(zip(rows.itertuples(), labels, colors, seeds)):
        ax.plot([r.lo, r.hi], [i, i], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([r.gain], [i], s=64, color=col, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(1.02, i, f"{r.gain:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]" + ("" if sd == 6 else f"  ({sd} seeds)"),
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    ax.set_yticks(range(len(rows)), labels, fontsize=9, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2, labelsize=8.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Balanced-accuracy gain over the ImageNet-only network (points)", fontsize=9, color=INK2)


def main():
    left, right = load()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.95),
                               facecolor=SURFACE)
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
    forest(a, left, [LABELS[f][0] for f in left.family], [GROUPS[LABELS[f][1]][1] for f in left.family],
           left.seeds.astype(int))
    a.set_title("DINO ViT-S: what PlantVillage training must keep", loc="left", fontsize=11, color=INK, pad=10)
    handles = [plt.Line2D([], [], marker="o", color=c, lw=2, markersize=6, label=n) for n, c in GROUPS.values()]
    a.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=8.5, frameon=False,
             labelcolor=INK, handlelength=1.6, columnspacing=1.4)
    forest(b, right, [n for _, n in BACKBONES], [BLUE] * len(right), right.seeds.astype(int))
    b.set_title("PlantVillage, by backbone", loc="left", fontsize=11, color=INK, pad=10)
    fig.suptitle("Few-shot dermoscopy on the untouched ISIC 2018 test set (classifiers fitted on HAM10000 shots; "
                 "mean over k = 5/20/50; 95% CI)", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.savefig(HERE / "isic_forest.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", HERE / "isic_forest.png")


if __name__ == "__main__":
    main()
