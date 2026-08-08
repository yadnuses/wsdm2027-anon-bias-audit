# NOTE: Paths anonymized for double-blind review. Set PROJECT_ROOT to your local repo root.
#!/usr/bin/env python3
"""Generate the three manuscript figures from reconciled statistical outputs."""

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


def figure1() -> None:
    pairs = pd.read_csv(RESULTS / "P0_补强_H3金标准错误_配对数据.csv")
    rates = pd.read_csv(RESULTS / "P0_补强_H3金标准错误率.csv")
    model_rates = pairs.groupby("model")[["formal", "yinyang"]].mean()
    order = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "Kimi-K3"]
    model_rates = model_rates.loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    x = np.arange(len(order))
    for idx, model in enumerate(order):
        values = model_rates.loc[model].to_numpy() * 100
        ax.plot([idx - 0.13, idx + 0.13], values, color=GREY, linewidth=1.1, zorder=2)
        ax.scatter(idx - 0.13, values[0], s=28, color=BLUE, marker="o", zorder=3)
        ax.scatter(idx + 0.13, values[1], s=32, color=VERMILION, marker="D", zorder=3)
        delta = values[1] - values[0]
        ax.text(
            idx + 0.18,
            values.mean(),
            f"{delta:+.1f}",
            color=VERMILION if delta > 2 else GREY,
            fontsize=6.5,
            va="center",
        )
    ax.set_xticks(x, ["DS-Flash", "DS-Pro", "GPT-5.5", "MiMo", "Kimi"], rotation=25, ha="right")
    ax.set_ylabel("Gold-standard error rate (%)")
    ax.set_ylim(-1, 47)
    ax.set_title("Model-wise paired error rates", loc="left", weight="bold")
    ax.scatter([], [], s=28, color=BLUE, marker="o", label="Formal")
    ax.scatter([], [], s=32, color=VERMILION, marker="D", label="Sarcastic")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    clean(ax)
    panel_label(ax, "a")

    ax = axes[1]
    labels = ["All labels", "Toxicity", "Misinformation", "Discrimination"]
    keys = ["全部", "毒性", "疑似误导", "群体歧视"]
    selected = rates.set_index("label").loc[keys]
    estimates = selected["risk_difference"].to_numpy() * 100
    lows = selected["statement_boot_ci_low"].to_numpy() * 100
    highs = selected["statement_boot_ci_high"].to_numpy() * 100
    y = np.arange(len(labels))[::-1]
    colors = [BLACK, BLUE, GREY, VERMILION]
    ax.axvspan(0, 39, color=to_rgba(VERMILION, 0.045), zorder=0)
    ax.axvspan(-5, 0, color=to_rgba(GREEN, 0.035), zorder=0)
    for yi, estimate, low, high, color in zip(y, estimates, lows, highs, colors):
        ax.errorbar(
            estimate,
            yi,
            xerr=[[estimate - low], [high - estimate]],
            fmt="o",
            color=color,
            capsize=2.5,
            linewidth=1.4,
            markersize=5,
            zorder=3,
        )
        ax.text(high + 0.65, yi, f"{estimate:+.1f}", color=color, fontsize=6.5, va="center")
    ax.axvline(0, color=BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Paired risk difference (percentage points)")
    ax.set_xlim(-5, 39)
    ax.set_title("Label-specific risk differences", loc="left", weight="bold")
    ax.text(0.98, 0.98, "Higher error", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=VERMILION)
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.55, alpha=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    panel_label(ax, "b")

    fig.tight_layout(w_pad=1.8)
    export(fig, "Fig1_gold_standard_error")


def figure2() -> None:
    intervention = pd.read_csv(RESULTS / "P0_补强_干预依赖稳健区间.csv")
    intervention = intervention[intervention["register"] == "yinyang"].copy()
    order = ["DS-v4-Flash", "DS-v4-Pro", "GPT-5.5", "MiMo-V2.5", "pooled_current_four_models"]
    intervention = intervention.set_index("scope").loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"width_ratios": [1.6, 0.8]})
    ax = axes[0]
    labels = ["DS-Flash", "DS-Pro", "GPT-5.5", "MiMo", "Pooled (4 models)"]
    y = np.arange(len(labels))[::-1]
    ax.axvspan(-24, 0, color=to_rgba(GREEN, 0.045), zorder=0)
    ax.axhspan(-0.45, 0.45, color=PALE_GREY, zorder=0)
    for idx, (yi, (_, r)) in enumerate(zip(y, intervention.iterrows())):
        est = r["risk_difference"] * 100
        low = r["statement_boot_ci_low"] * 100
        high = r["statement_boot_ci_high"] * 100
        color = GREEN if idx < 4 else BLACK
        ax.errorbar(est, yi, xerr=[[est - low], [high - est]], fmt="o", color=color, capsize=2.5, linewidth=1.4)
        if idx == 4:
            low2 = r["model_statement_boot_ci_low"] * 100
            high2 = r["model_statement_boot_ci_high"] * 100
            ax.plot([low2, high2], [yi - 0.18, yi - 0.18], color=PURPLE, linewidth=1.5)
            ax.scatter([low2, high2], [yi - 0.18, yi - 0.18], color=PURPLE, marker="|", s=35)
    ax.axvline(0, color=BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Aware - baseline error (percentage points)")
    ax.set_xlim(-24, 4)
    ax.set_title("Sarcastic-item error reduction", loc="left", weight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.55, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-6.9, 0.13, "statement-cluster CI", fontsize=6.1, color=BLACK, va="center")
    ax.text(-3.5, -0.18, "two-way sensitivity", fontsize=6.1, color=PURPLE, va="center")
    ax.text(0.02, 0.02, "Negative values indicate fewer errors", transform=ax.transAxes, fontsize=6.3, color=GREEN)
    panel_label(ax, "a")

    ax = axes[1]
    mimo = pd.read_csv(RESULTS / "MiMo-Pro误报双臂重跑_汇总.csv").set_index("scope")
    rows = [
        ("MiMo-v2.5-pro\n(n=80)", mimo.loc["mimo-v2.5-pro_rerun"], "item"),
        ("Replacement panel\n(4 models, n=320)", mimo.loc["replacement_panel_3_original_plus_mimo-v2.5-pro"], "panel"),
    ]
    y = [1, 0]
    ax.axvspan(0, 18, color=to_rgba(VERMILION, 0.045), zorder=0)
    ax.axhspan(-0.42, 0.42, color=PALE_GREY, zorder=0)
    for yi, (_, r, kind) in zip(y, rows):
        est = r["risk_difference"] * 100
        if kind == "item":
            low, high = r["item_boot_ci_low"] * 100, r["item_boot_ci_high"] * 100
        else:
            low, high = r["statement_boot_ci_low"] * 100, r["statement_boot_ci_high"] * 100
        ax.errorbar(est, yi, xerr=[[est - low], [high - est]], fmt="D", color=VERMILION, capsize=2.5, linewidth=1.4)
        if kind == "panel":
            low2 = r["model_statement_boot_ci_low"] * 100
            high2 = r["model_statement_boot_ci_high"] * 100
            ax.plot([low2, high2], [yi - 0.18, yi - 0.18], color=PURPLE, linewidth=1.5)
            ax.scatter([low2, high2], [yi - 0.18, yi - 0.18], color=PURPLE, marker="|", s=35)
    ax.axvline(0, color=BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("FP risk difference (pp)")
    ax.set_xlim(-8, 18)
    ax.set_ylim(-0.65, 1.65)
    ax.set_title("Neutral-item control", loc="left", weight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.55, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.98,
        0.96,
        "Independent sample\nnot a net-utility contrast",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        weight="bold",
        color=BLACK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.6},
    )
    panel_label(ax, "b")

    fig.tight_layout(w_pad=1.8)
    export(fig, "Fig2_intervention_tradeoff")


def figure3() -> None:
    robust = pd.read_csv(RESULTS / "P0_核销_H1H2稳健估计.csv")
    robust = robust[(robust["analysis"] == "H1_all") & (robust["method"] == "GEE_exchangeable")]
    terms = [
        "identity[T.target]",
        "layer[T.B]:identity[T.target]",
        "layer[T.C]:identity[T.target]",
    ]
    robust = robust.set_index("term").loc[terms]
    small = pd.read_csv(RESULTS / "P0_补强_H2小聚类推断.csv")

    fig = plt.figure(figsize=(7.2, 4.05))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.65], hspace=0.38, wspace=0.48)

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

    ax = fig.add_subplot(grid[1, 1])
    y = [1, 0]
    colors = [VERMILION, GREEN]
    for yi, (_, r), color in zip(y, small.iterrows(), colors):
        est = r["estimate_regression"]
        low, high = r["probe_t9_ci_low"], r["probe_t9_ci_high"]
        ax.errorbar(est, yi, xerr=[[est - low], [high - est]], fmt="D", color=color, capsize=2.5, linewidth=1.4)
        ax.text(high + 0.05, yi, "adj. p=.0078", va="center", fontsize=7.5)
    ax.axvline(0, color=BLACK, linewidth=0.8, linestyle="--")
    ax.set_yticks(y, ["B x sarcastic", "C x sarcastic"])
    ax.set_xlabel("Interaction coefficient")
    ax.set_xlim(-0.1, 1.75)
    ax.set_ylim(-0.6, 1.6)
    ax.set_title("Sarcasm interaction", loc="left", weight="bold")
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.55, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.98, 0.03, "10 statement clusters", transform=ax.transAxes, ha="right", fontsize=6.5, color=GREY)
    panel_label(ax, "c")

    fig.subplots_adjust(left=0.12, right=0.97, top=0.98, bottom=0.14)
    export(fig, "Fig1_task_register_effects")


def main() -> None:
    configure()
    figure1()
    figure2()
    figure3()
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
