"""Reliability diagram: predicted xG against the observed goal rate, by decile of predicted xG."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from xglab.model import Evaluation, Result

INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = {"test": "#257de0", "world_cup": "#f47230"}
LIMIT = 0.45


def _series(axes, evaluation: Evaluation, color: str, label: str, offset: float) -> None:
    table = evaluation.calibration[evaluation.calibration["shots"] > 0]
    x = table["mean_xg"] + offset
    y = table["goal_rate"]
    axes.errorbar(
        x,
        y,
        yerr=[y - table["low"], table["high"] - y],
        fmt="none",
        ecolor=color,
        elinewidth=1.2,
        alpha=0.55,
        capsize=0,
        zorder=2,
    )
    axes.plot(x, y, color=color, linewidth=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    axes.plot(
        x,
        y,
        linestyle="none",
        marker="o",
        markersize=7,
        markerfacecolor=color,
        markeredgecolor=SURFACE,
        markeredgewidth=2,
        label=label,
        zorder=4,
    )


def figure(result: Result):
    fig, axes = plt.subplots(figsize=(7.2, 7.0), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    axes.set_facecolor(SURFACE)
    axes.plot([0, LIMIT], [0, LIMIT], color=AXIS, linewidth=1.5, zorder=1)
    axes.text(
        0.405, 0.388, "perfect calibration", color=INK_2, fontsize=9, rotation=45, ha="center", va="center"
    )
    _series(axes, result.test, SERIES["test"], f"League matches from {result.cutoff[:10]} (test)", -0.002)
    _series(axes, result.world_cup, SERIES["world_cup"], "World Cup 2018", 0.002)
    axes.set_xlim(0, LIMIT)
    axes.set_ylim(0, LIMIT)
    axes.set_aspect("equal")
    axes.set_xlabel("Predicted xG, mean of the bin", color=INK_2)
    axes.set_ylabel("Observed goal rate", color=INK_2)
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    axes.tick_params(colors=INK_2, length=0)
    fig.text(0.075, 0.955, "Calibration on later matches", fontsize=14, fontweight="bold", color=INK)
    fig.text(
        0.075,
        0.905,
        f"Model trained on league shots before {result.cutoff[:10]}. Bins: deciles of the "
        "predicted xG\non the training shots. Bars: 95% intervals of the observed goal rate.",
        fontsize=9,
        color=INK_2,
        linespacing=1.4,
    )
    legend = axes.legend(loc="upper left", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK_2)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.875, bottom=0.07)
    return fig


def save(result: Result, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = figure(result)
    fig.savefig(path, dpi=200, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
