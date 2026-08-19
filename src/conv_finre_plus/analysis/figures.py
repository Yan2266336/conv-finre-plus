"""Figures for the Conv-FinRe+ analyses.

Colour follows the dataviz skill's default categorical palette, used unchanged
and assigned in fixed slot order (never cycled). Every figure ships with a
same-named CSV table, which satisfies the relief rule for the low-contrast
slots. Two measures of different scale get two subplots, never two y-axes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

# dataviz reference palette, light mode, in validated slot order.
PALETTE = [
    "#2a78d6",   # blue
    "#eb6834",   # orange
    "#1baf7a",   # aqua
    "#eda100",   # yellow
    "#e87ba4",   # magenta
    "#008300",   # green
    "#4a3aa7",   # violet
    "#e34948",   # red
]

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#c9c8c3"
ZERO_LINE = "#52514e"

_LINEWIDTH = 2.0
_MARKERSIZE = 5.0


def colour_for(index: int) -> str:
    """Fixed-order assignment. A 9th series is a signal to facet, not to cycle."""
    if index >= len(PALETTE):
        raise ValueError(
            f"series {index} exceeds the {len(PALETTE)}-slot palette; "
            "fold the tail into 'Other' or use small multiples"
        )
    return PALETTE[index]


def build_colour_map(entities: Sequence[str]) -> Dict[str, str]:
    """Stable entity -> colour map.

    Colour must follow the entity, never its rank: build this once from the
    full roster and pass it to every figure in a run, so a model keeps its
    colour across charts and dropping one does not repaint the others.
    """
    ordered = sorted(set(entities))
    return {name: colour_for(i) for i, name in enumerate(ordered)}


def _style(axis, xlabel: str, ylabel: str, title: str = "") -> None:
    axis.set_xlabel(xlabel, fontsize=11, color=TEXT_PRIMARY)
    axis.set_ylabel(ylabel, fontsize=11, color=TEXT_PRIMARY)
    if title:
        axis.set_title(title, fontsize=12, color=TEXT_PRIMARY)
    axis.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4, color=GRID_COLOR)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=10)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOR)


def save_figure(fig: Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def learning_curve(
    scored: pd.DataFrame,
    metric: str = "uNDCG",
    title: str = "",
    path: Optional[str | Path] = None,
    colour_map: Optional[Dict[str, str]] = None,
    min_valid_rate: float = 0.0,
) -> Figure:
    """Metric against decision step, one line per model, clustered SE bars.

    ``min_valid_rate`` drops models whose responses were unusable. A model that
    never produced a ranking plots as a flat zero and compresses every real
    curve into the top of the axis -- it has no learning curve to show. The
    failure itself belongs in the summary table and bar chart, where it is the
    headline rather than a nuisance; callers must report what was excluded.
    """
    if min_valid_rate > 0.0 and "perm_valid" in scored.columns:
        keep = scored.groupby("model")["perm_valid"].mean()
        scored = scored[scored["model"].isin(keep[keep >= min_valid_rate].index)]

    colours = colour_map or build_colour_map(scored["model"].unique())
    fig, axis = plt.subplots(figsize=(8.5, 5))
    for index, (model, block) in enumerate(scored.groupby("model", sort=True)):
        per_step = block.groupby("step")[metric].agg(["mean", "std", "count"])
        se = per_step["std"] / np.sqrt(per_step["count"].clip(lower=1))
        axis.errorbar(
            per_step.index, per_step["mean"], yerr=se.fillna(0.0),
            marker="o", markersize=_MARKERSIZE, linewidth=_LINEWIDTH,
            elinewidth=1, capsize=3, color=colours[str(model)], label=str(model),
        )
    _style(axis, "Decision step $t$", f"Mean {metric}", title)
    axis.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def model_comparison_bars(
    summary: pd.DataFrame,
    metric: str = "uNDCG",
    path: Optional[str | Path] = None,
) -> Figure:
    """Horizontal bars with the clustered interval drawn as the error bar.

    One measure, one series: the axis labels carry identity, so every bar takes
    the same colour. Colouring bars by their sort position would make colour
    follow rank instead of entity -- the same model would change colour between
    charts, and adding a model would repaint the rest.
    """
    frame = summary.sort_values(f"{metric}_mean")
    fig, axis = plt.subplots(figsize=(8, 0.5 * len(frame) + 2))

    positions = np.arange(len(frame))
    means = frame[f"{metric}_mean"].to_numpy()
    lows = np.clip(means - frame[f"{metric}_lo"].to_numpy(), 0, None)
    highs = np.clip(frame[f"{metric}_hi"].to_numpy() - means, 0, None)

    axis.barh(
        positions, means, height=0.6,
        color=colour_for(0),
        xerr=np.vstack([lows, highs]),
        error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3},
    )
    axis.set_yticks(positions)
    axis.set_yticklabels(frame["model"], fontsize=10, color=TEXT_PRIMARY)
    _style(axis, f"Mean {metric} (user-clustered 95% CI)", "")
    axis.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4, color=GRID_COLOR)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def history_ablation_plot(
    table: pd.DataFrame, path: Optional[str | Path] = None
) -> Figure:
    """Grouped bars: one group per model, one bar per history condition."""
    conditions = sorted(table["condition_name"].unique())
    models = sorted(table["model"].unique())
    width = 0.8 / max(1, len(conditions))

    fig, axis = plt.subplots(figsize=(min(1.15 * len(models) + 3, 14), 5))
    positions = np.arange(len(models))
    for index, condition in enumerate(conditions):
        block = table[table["condition_name"] == condition].set_index("model")
        means = np.array([block["mean"].get(m, np.nan) for m in models])
        lows = np.clip(means - np.array([block["lo"].get(m, np.nan) for m in models]),
                       0, None)
        highs = np.clip(np.array([block["hi"].get(m, np.nan) for m in models]) - means,
                        0, None)
        axis.bar(
            positions + index * width, means, width * 0.9,
            color=colour_for(index), label=str(condition),
            yerr=np.vstack([lows, highs]),
            error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 2},
        )
    axis.set_xticks(positions + width * (len(conditions) - 1) / 2)
    axis.set_xticklabels(models, rotation=30, ha="right", fontsize=9,
                         color=TEXT_PRIMARY)
    _style(axis, "", "Mean score (user-clustered 95% CI)")
    # Above the plot, never floating over the bars.
    axis.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY,
                loc="lower left", bbox_to_anchor=(0, 1.01),
                ncol=len(conditions))
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def augmentation_curve(
    gain_table: pd.DataFrame, path: Optional[str | Path] = None
) -> Figure:
    """Gain(h, s, z) against human sample size, with the zero line marked."""
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.axhline(0.0, color=ZERO_LINE, linewidth=1, linestyle="-", zorder=1)

    frame = gain_table.sort_values("h")
    axis.plot(frame["h"], frame["mean_gain"], marker="o",
              markersize=_MARKERSIZE, linewidth=_LINEWIDTH,
              color=colour_for(0), label="mean gain", zorder=3)
    axis.fill_between(frame["h"], frame["lo"], frame["hi"],
                      color=colour_for(0), alpha=0.18, linewidth=0, zorder=2)

    _style(axis, "Human users $h$", r"Gain in Kendall $\tau$ vs full cohort")
    axis.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def convergence_plot(
    convergence: pd.DataFrame, path: Optional[str | Path] = None
) -> Figure:
    """Two stacked panels rather than one dual-axis plot.

    Top: the lambda/gamma path as evidence accumulates.
    Bottom: held-out next-choice log-probability.
    """
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.5, 7), sharex=True, gridspec_kw={"hspace": 0.15})

    users = sorted(convergence["user"].unique())
    for index, user in enumerate(users):
        block = convergence[convergence["user"] == user].sort_values("step")
        colour = colour_for(index % len(PALETTE))
        top.plot(block["step"], block["lambda"], linewidth=_LINEWIDTH,
                 color=colour, label=str(user))
        top.plot(block["step"], block["gamma"], linewidth=_LINEWIDTH,
                 color=colour, linestyle="--", alpha=0.7)
        bottom.plot(block["step"], block["heldout_logprob"],
                    linewidth=_LINEWIDTH, color=colour)

    _style(top, "", r"$\hat\lambda$ (solid), $\hat\gamma$ (dashed)")
    _style(bottom, "Decision step $t$", "Held-out log-probability")
    if len(users) <= len(PALETTE):
        top.legend(fontsize=8, frameon=False, ncol=2, labelcolor=TEXT_SECONDARY)
    if path:
        save_figure(fig, path)
    return fig


def difference_vs_mean_plot(
    a_scores: Dict[str, float],
    b_scores: Dict[str, float],
    a_label: str = "A",
    b_label: str = "B",
    path: Optional[str | Path] = None,
) -> Figure:
    """Bland-Altman: does one source compress or inflate scores? (spec §5.10)

    Plotting difference against mean separates a constant offset (bias line
    away from zero) from scale compression (a sloping cloud), which a scatter
    of one score against the other hides.
    """
    models = sorted(set(a_scores) & set(b_scores))
    if len(models) < 2:
        raise ValueError("difference_vs_mean_plot needs at least 2 shared models")

    a = np.array([a_scores[m] for m in models], dtype=float)
    b = np.array([b_scores[m] for m in models], dtype=float)
    means = (a + b) / 2.0
    diffs = a - b

    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 0.0

    fig, axis = plt.subplots(figsize=(7.5, 5))
    axis.axhline(0.0, color=ZERO_LINE, linewidth=1, zorder=1)
    axis.axhline(bias, color=colour_for(1), linewidth=_LINEWIDTH,
                 linestyle="--", zorder=2, label=f"bias = {bias:+.4f}")
    for limit in (bias + 1.96 * sd, bias - 1.96 * sd):
        axis.axhline(limit, color=colour_for(1), linewidth=1,
                     linestyle=":", alpha=0.7, zorder=2)

    axis.scatter(means, diffs, s=60, color=colour_for(0), zorder=3)
    for model, x, y in zip(models, means, diffs):
        axis.annotate(model, (x, y), fontsize=8, color=TEXT_SECONDARY,
                      xytext=(4, 4), textcoords="offset points")

    _style(axis, f"Mean of {a_label} and {b_label}", f"{a_label} - {b_label}")
    axis.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def signal_dependence_plot(
    dependence: pd.DataFrame,
    control_models: Sequence[str] = ("oracle_reference", "pure_momentum", "random"),
    path: Optional[str | Path] = None,
) -> Figure:
    """Slope of each model's score on the reference-vs-momentum agreement.

    A dot-and-interval plot rather than eleven overlapping regression lines:
    the quantity of interest is one number per model with its uncertainty, and
    the synthetic controls are what make it readable. Colour marks control vs
    evaluated model -- an entity distinction, not a rank.
    """
    frame = dependence.sort_values("slope").reset_index(drop=True)
    controls = set(control_models)

    fig, axis = plt.subplots(figsize=(8.5, 0.42 * len(frame) + 2))
    axis.axvline(0.0, color=ZERO_LINE, linewidth=1, zorder=1)

    positions = np.arange(len(frame))
    for position, row in zip(positions, frame.itertuples()):
        is_control = row.model in controls
        colour = colour_for(1) if is_control else colour_for(0)
        axis.plot([row.slope_lo, row.slope_hi], [position, position],
                  color=colour, linewidth=_LINEWIDTH, alpha=0.8, zorder=2)
        axis.scatter([row.slope], [position], s=70, color=colour,
                     marker="D" if is_control else "o", zorder=3)

    axis.set_yticks(positions)
    axis.set_yticklabels(frame["model"], fontsize=9, color=TEXT_PRIMARY)
    _style(axis, "Slope of score on reference-vs-momentum agreement", "")
    axis.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4, color=GRID_COLOR)

    handles = [
        plt.Line2D([], [], color=colour_for(0), marker="o", linestyle="-",
                   linewidth=_LINEWIDTH, label="evaluated model"),
        plt.Line2D([], [], color=colour_for(1), marker="D", linestyle="-",
                   linewidth=_LINEWIDTH, label="synthetic control"),
    ]
    axis.legend(handles=handles, fontsize=9, frameon=False,
                labelcolor=TEXT_SECONDARY, loc="lower right")
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def personalisation_curve_plot(
    curve: pd.DataFrame, path: Optional[str | Path] = None
) -> Figure:
    """Cross-user label agreement against accumulated behavioural evidence.

    Two panels rather than two y-axes: agreement on top, parameter spread below.
    """
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.5, 6.5), sharex=True, gridspec_kw={"hspace": 0.15})

    frame = curve.sort_values("step")
    top.plot(frame["step"], frame["cross_user_tau"], marker="o",
             markersize=_MARKERSIZE, linewidth=_LINEWIDTH, color=colour_for(0))
    top.axhline(1.0, color=ZERO_LINE, linewidth=1, linestyle=":",
                label="identical labels across users")

    bottom.plot(frame["step"], frame["lambda_spread"], marker="o",
                markersize=_MARKERSIZE, linewidth=_LINEWIDTH,
                color=colour_for(1), label=r"$\lambda$ spread")
    bottom.plot(frame["step"], frame["gamma_spread"], marker="s",
                markersize=_MARKERSIZE, linewidth=_LINEWIDTH,
                color=colour_for(2), label=r"$\gamma$ spread")

    _style(top, "", r"Cross-user Kendall $\tau$")
    _style(bottom, "Decision step $t$", "Parameter spread across users")
    top.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    bottom.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    if path:
        save_figure(fig, path)
    return fig
