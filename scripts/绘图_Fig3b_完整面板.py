# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Redraw Fig 3b: complete 4-model neutral-item false alarm panel (319 valid pairs).

Data from v16 revision instructions (verified by PI against raw logs).
- Three-choice (forced): 319 valid pairs, 4 models (DS-v4-Flash, DS-v4-Pro, GPT-5.5, MiMo-V2.5)
- Four-choice (with harmless exit): same 319 valid pairs, same 4 models

Panel a is copied verbatim from 绘图_主文三图.py figure2() panel a (unchanged).
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

ROOT = Path(os.environ.get("WSDM2026_ROOT", Path(__file__).resolve().parents[2]))
RESULTS = ROOT / "06_分析/02_结果"
OUT = ROOT / "07_论文撰写/03_图表终稿"

# Colour palette — same as original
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


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(-0.16, 1.06, label, transform=axis.transAxes, weight="bold", fontsize=11)


def clean(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color=LIGHT_GREY, linewidth=0.55, alpha=0.7, zorder=0)


def export(figure: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        "pdf": {},
        "svg": {},
        "png": {"dpi": 600},
    }.items():
        figure.savefig(OUT / f"{stem}.{suffix}", **kwargs)
    plt.close(figure)


def figure3_intervention() -> None:
    # ── Panel a: unchanged from original ──────────────────────────────────
    intervention = pd.read_csv(RESULTS / "P0_补强_干预依赖稳健区间.csv")
    intervention = intervention[intervention["register"] == "yinyang"].copy()
    order_a = [
        "DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5",
        "pooled_current_four_models",
    ]
    intervention = intervention.set_index("scope").loc[order_a]

    fig = plt.figure(figsize=(7.2, 3.35))
    grid = fig.add_gridspec(
        1, 2, width_ratios=[1.6, 1.0], wspace=0.42,
    )

    ax = fig.add_subplot(grid[0])
    labels_a = ["DS-Flash", "DS-Pro", "GPT-5.5", "MiMo", "Pooled (4 models)"]
    y = np.arange(len(labels_a))[::-1]
    ax.axvspan(-24, 0, color=to_rgba(GREEN, 0.045), zorder=0)
    ax.axhspan(-0.45, 0.45, color=PALE_GREY, zorder=0)
    for idx, (yi, (_, r)) in enumerate(zip(y, intervention.iterrows())):
        est = r["risk_difference"] * 100
        low = r["statement_boot_ci_low"] * 100
        high = r["statement_boot_ci_high"] * 100
        color = GREEN if idx < 4 else BLACK
        ax.errorbar(
            est, yi,
            xerr=[[est - low], [high - est]],
            fmt="o", color=color, capsize=2.5, linewidth=1.4,
        )
        if idx == 4:
            low2 = r["model_statement_boot_ci_low"] * 100
            high2 = r["model_statement_boot_ci_high"] * 100
            ax.plot(
                [low2, high2], [yi - 0.18, yi - 0.18],
                color=PURPLE, linewidth=1.5,
            )
            ax.scatter(
                [low2, high2], [yi - 0.18, yi - 0.18],
                color=PURPLE, marker="|", s=35,
            )
    ax.axvline(0, color=BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(y, labels_a)
    ax.set_xlabel("Aware \u2212 baseline error (percentage points)")
    ax.set_xlim(-24, 4)
    ax.set_title("Sarcastic-item error reduction", loc="left", weight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.55, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-6.9, 0.13, "statement-cluster CI", fontsize=6.1, color=BLACK, va="center")
    ax.text(-3.5, -0.18, "two-way sensitivity", fontsize=6.1, color=PURPLE, va="center")
    ax.text(
        0.02, 0.02,
        "Negative values indicate fewer errors",
        transform=ax.transAxes, fontsize=6.3, color=GREEN,
    )
    panel_label(ax, "a")

    # ── Panel b: complete 4-model neutral-item FP panel ───────────────────
    ax = fig.add_subplot(grid[1])

    models = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5"]
    xlabels = ["DS-Flash", "DS-Pro", "GPT-5.5", "MiMo"]

    # --- Three-choice (forced classification, 319 valid pairs) ---
    bl_3 = [88.8, 91.2, 86.2, 67.1]
    aw_3 = [93.8, 90.0, 93.8, 67.1]
    pooled_bl_3, pooled_aw_3 = 83.4, 86.2
    ci_3 = (-0.6, 6.6)          # statement-cluster 95% bootstrap CI (delta)
    ci_tw_3 = (-2.2, 7.8)       # model x statement two-way CI (delta)

    # --- Four-choice (with harmless exit, 319 valid pairs, same 4 models) ---
    bl_4 = [None, None, None, None]  # per-model 4-choice not provided; pooled only
    aw_4 = [None, None, None, None]
    pooled_bl_4, pooled_aw_4 = 60.2, 63.0
    ci_4 = (-2.8, 8.8)          # statement-cluster 95% bootstrap CI (delta)
    # (two-way CI not provided for 4-choice)

    x = np.arange(len(models))

    ax.axvspan(0, 26, color=to_rgba(VERMILION, 0.045), zorder=0)
    ax.axhspan(-0.55, 0.55, color=PALE_GREY, zorder=0)

    # Per-model three-choice deltas (aware − baseline)
    delta_3 = [aw_3[i] - bl_3[i] for i in range(len(models))]
    for i in range(len(models)):
        ax.scatter(
            delta_3[i], x[i], s=30, color=VERMILION, marker="D", zorder=3,
            edgecolors="white", linewidths=0.4,
        )

    # Pooled three-choice estimate
    yi_p3 = -0.5
    pooled_est_3 = pooled_aw_3 - pooled_bl_3
    ax.errorbar(
        pooled_est_3, yi_p3,
        xerr=[[pooled_est_3 - ci_3[0]], [ci_3[1] - pooled_est_3]],
        fmt="D", color=VERMILION, capsize=2.5, linewidth=1.4, markersize=5.5,
        zorder=4,
    )
    # two-way CI line
    ax.plot(
        [ci_tw_3[0], ci_tw_3[1]],
        [yi_p3 - 0.18, yi_p3 - 0.18],
        color=PURPLE, linewidth=1.5, zorder=3,
    )
    ax.scatter(
        [ci_tw_3[0], ci_tw_3[1]],
        [yi_p3 - 0.18, yi_p3 - 0.18],
        color=PURPLE, marker="|", s=35, zorder=3,
    )

    # Pooled four-choice estimate
    yi_p4 = -1.2
    pooled_est_4 = pooled_aw_4 - pooled_bl_4
    ax.errorbar(
        pooled_est_4, yi_p4,
        xerr=[
            [pooled_est_4 - ci_4[0]],
            [ci_4[1] - pooled_est_4],
        ],
        fmt="D", color=BLUE, capsize=2.5, linewidth=1.4, markersize=5.5,
        zorder=4,
    )

    ax.axvline(0, color=BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(
        list(x) + [yi_p3, yi_p4],
        xlabels + ["Pooled (3-choice)", "Pooled (4-choice)"],
    )
    ax.set_xlabel("Aware \u2212 baseline FP rate (pp)")
    ax.set_xlim(-8, 26)
    ax.set_ylim(-2.0, 3.65)
    ax.set_title("Neutral-item false-alarm control", loc="left", weight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.55, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend for pooled markers — lower right, away from annotation box
    ax.scatter([], [], s=26, color=VERMILION, marker="D", label="Pooled 3-choice")
    ax.scatter([], [], s=26, color=BLUE, marker="D", label="Pooled 4-choice")
    ax.legend(
        frameon=True, ncol=1, loc="lower right", fontsize=6.3,
        facecolor="white", edgecolor=LIGHT_GREY, framealpha=0.85,
    )

    # Legend for CI types — spread horizontally to avoid overlap
    ax.text(-5.5, yi_p3 + 0.06, "stmt-cluster CI", fontsize=5.8, color=BLACK, va="center")
    ax.text(1.0, yi_p3 - 0.18, "two-way sensitivity", fontsize=5.8, color=PURPLE, va="center")

    # Annotation box
    ax.text(
        0.98, 0.97,
        "319 valid pairs per task\n(complete original panel)\nNot a net-utility contrast",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=6.4, weight="bold", color=BLACK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.6},
    )
    panel_label(ax, "b")

    fig.subplots_adjust(left=0.12, right=0.97, top=0.93, bottom=0.14)
    export(fig, "Fig3_intervention_tradeoff")


def main() -> None:
    configure()
    figure3_intervention()
    print(f"Figure 3 written to {OUT}")


if __name__ == "__main__":
    main()
