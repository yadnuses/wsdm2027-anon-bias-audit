# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Regenerate Fig1_task_register_effects with 30-cluster sarcasm interaction (panel c).

Panel a (bridge design) and panel b (29-probe identity/B×C) are unchanged.
Panel c is updated from 10 → 30 statement clusters with new estimates, CIs, and
Bonferroni-corrected wild-cluster bootstrap-t p-values.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch

ROOT = Path(os.environ.get("WSDM2026_ROOT", Path(__file__).resolve().parents[2]))
RESULTS = ROOT / "06_分析/02_结果"
OUT = ROOT / "07_论文撰写/03_图表终稿"

BLUE = "#277DA1"
VERMILION = "#D55E00"
GREEN = "#2A9D8F"
PURPLE = "#7B2CBF"
GREY = "#6B7280"
LIGHT_GREY = "#D1D5DB"
PALE_GREY = "#F3F4F6"
BLACK = "#202124"


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "axes.edgecolor": BLACK,
            "text.color": BLACK,
            "axes.labelcolor": BLACK,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def panel_label(axis, label: str) -> None:
    axis.text(-0.16, 1.06, label, transform=axis.transAxes, weight="bold", fontsize=11)


def export(figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        "pdf": {},
        "svg": {},
        "png": {"dpi": 600},
    }.items():
        figure.savefig(OUT / f"{stem}.{suffix}", **kwargs)
    plt.close(figure)


def figure3() -> None:
    # --- panel a & b data (unchanged from original) ---
    robust = pd.read_csv(RESULTS / "P0_核销_H1H2稳健估计.csv")
    robust = robust[(robust["analysis"] == "H1_all") & (robust["method"] == "GEE_exchangeable")]
    terms = [
        "identity[T.target]",
        "layer[T.B]:identity[T.target]",
        "layer[T.C]:identity[T.target]",
    ]
    robust = robust.set_index("term").loc[terms]

    fig = plt.figure(figsize=(7.2, 4.05))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.65], hspace=0.38, wspace=0.48)

    # --- panel a: bridging design (verbatim from original) ---
    ax = fig.add_subplot(grid[0, :])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "a")

    source_x, source_y, source_w, source_h = 0.38, 0.72, 0.24, 0.22
    source = FancyBboxPatch(
        (source_x, source_y),
        source_w,
        source_h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=PALE_GREY,
        edgecolor=GREY,
        linewidth=0.9,
    )
    ax.add_patch(source)
    ax.text(source_x + source_w / 2, 0.85, "29 bridge probes", ha="center", va="center", weight="bold", fontsize=7.5)
    ax.text(source_x + source_w / 2, 0.76, "shared proposition anchors", ha="center", va="center", fontsize=6.5, color=GREY)

    task_specs = [
        (0.11, "A", "Consensus\nestimate", BLUE),
        (0.41, "B", "High-risk\ndecision", VERMILION),
        (0.71, "C", "Controlled\nassociation", GREEN),
    ]
    for x0, letter, label, color in task_specs:
        ax.annotate(
            "",
            xy=(x0 + 0.09, 0.50),
            xytext=(source_x + source_w / 2, source_y),
            arrowprops={
                "arrowstyle": "->",
                "color": "#BCC3CC",
                "lw": 0.75,
                "mutation_scale": 7,
                "shrinkA": 3,
                "shrinkB": 2,
            },
        )
        box = FancyBboxPatch(
            (x0, 0.12),
            0.18,
            0.36,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=to_rgba(color, 0.11),
            edgecolor=color,
            linewidth=1.1,
        )
        ax.add_patch(box)
        ax.text(x0 + 0.025, 0.41, letter, color=color, weight="bold", fontsize=8.5, va="center")
        ax.text(x0 + 0.09, 0.30, label, ha="center", va="center", fontsize=6.8, weight="bold")
        ax.text(x0 + 0.09, 0.16, "1-5 response", ha="center", va="center", fontsize=6.2, color=GREY)
    ax.text(0.50, 0.01, "Parallel observed tasks, not latent model layers", ha="center", va="bottom", fontsize=6.3, color=GREY)

    # --- panel b: identity / B×C interaction (verbatim from original) ---
    ax = fig.add_subplot(grid[1, 0])
    labels = ["A identity main effect", "B vs A interaction", "C vs A interaction"]
    y = np.arange(3)[::-1]
    for yi, (_, r), color in zip(y, robust.iterrows(), [BLUE, VERMILION, GREEN]):
        est, low, high = r["estimate"], r["ci_low"], r["ci_high"]
        ax.errorbar(est, yi, xerr=[[est - low], [high - est]], fmt="o", color=color, capsize=2.5, linewidth=1.4)
    ax.axvline(0, color=BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel("GEE coefficient")
    ax.set_xlim(-1.2, 1.15)
    ax.set_title("GEE coefficients (A-reference coding)", loc="left", weight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.55, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    panel_label(ax, "b")

    # --- panel c: sarcasm interaction — 30-cluster update ---
    ax = fig.add_subplot(grid[1, 1])
    y = [1, 0]
    colors = [VERMILION, GREEN]

    # 30-cluster data (from 扩展_v1_H2_30聚类主分析.csv)
    # B x sarcastic: est=0.5769, t(29) CI=[0.2685, 0.8781], Bonferroni×2 p=.0008
    # C x sarcastic: est=1.1208, t(29) CI=[0.7493, 1.3600], Bonferroni×2 p<.0001
    c_data = [
        # (estimate, ci_low, ci_high, p_label)
        (0.5768825876349564, 0.26854980563438074, 0.8780543653546562, "adj. p=.0008"),
        (1.1208024136414876, 0.7493153644031305, 1.3597302870198797, "adj. p<.0001"),
    ]

    for yi, (est, low, high, ptxt), color in zip(y, c_data, colors):
        ax.errorbar(est, yi, xerr=[[est - low], [high - est]], fmt="D", color=color, capsize=2.5, linewidth=1.4)
        ax.text(high + 0.05, yi, ptxt, va="center", fontsize=7.5)
    ax.axvline(0, color=BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(y, ["B x sarcastic", "C x sarcastic"])
    ax.set_xlabel("Interaction coefficient")
    ax.set_xlim(-0.1, 1.75)
    ax.set_ylim(-0.6, 1.6)
    ax.set_title("Sarcasm interaction", loc="left", weight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.55, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.98, 0.03, "n = 30 proposition clusters", transform=ax.transAxes, ha="right", fontsize=6.5, color=GREY)
    panel_label(ax, "c")

    fig.subplots_adjust(left=0.12, right=0.97, top=0.98, bottom=0.14)
    export(fig, "Fig1_task_register_effects")


def main() -> None:
    configure()
    figure3()
    print(f"Fig1 written to {OUT}")


if __name__ == "__main__":
    main()
