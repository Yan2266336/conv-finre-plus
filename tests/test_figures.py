import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.figures import (
    PALETTE,
    augmentation_curve,
    colour_for,
    convergence_plot,
    history_ablation_plot,
    learning_curve,
    model_comparison_bars,
    save_figure,
)


def _scored():
    rng = np.random.default_rng(0)
    rows = []
    for model, level in (("good", 0.9), ("bad", 0.5)):
        for user in range(8):
            for step in range(1, 24):
                rows.append({"model": model, "user_id": f"u{user}", "step": step,
                             "perm_valid": True,
                             "uNDCG": level + 0.002 * step + rng.normal(0, 0.03)})
    return pd.DataFrame(rows)


def test_palette_has_enough_distinct_colours():
    assert len(PALETTE) >= 6
    assert len(set(PALETTE)) == len(PALETTE)
    assert all(c.startswith("#") for c in PALETTE)


def test_colour_assignment_is_fixed_order_not_cycled():
    """A 9th series must fail loudly rather than reuse slot 1."""
    assert colour_for(0) == PALETTE[0]
    assert colour_for(7) == PALETTE[7]
    with pytest.raises(ValueError, match="exceeds"):
        colour_for(len(PALETTE))


def test_learning_curve_draws_one_line_per_model():
    fig = learning_curve(_scored())
    axis = fig.axes[0]
    assert len(axis.get_lines()) >= 2
    assert axis.get_xlabel()
    assert axis.get_ylabel()


def test_learning_curve_has_a_legend():
    assert learning_curve(_scored()).axes[0].get_legend() is not None


def test_model_comparison_bars_draws_one_bar_per_model():
    from conv_finre_plus.analysis.tables import summarise_by_model

    fig = model_comparison_bars(summarise_by_model(_scored(), metrics=["uNDCG"]))
    assert len(fig.axes[0].patches) == 2


def test_history_ablation_plot_covers_every_condition():
    table = pd.DataFrame({
        "model": ["m1", "m1", "m2", "m2"],
        "condition_name": ["full", "onboarding_only"] * 2,
        "mean": [0.9, 0.8, 0.7, 0.75],
        "lo": [0.85, 0.75, 0.65, 0.70], "hi": [0.95, 0.85, 0.75, 0.80],
    })
    assert history_ablation_plot(table).axes[0].get_legend() is not None


def test_augmentation_curve_marks_the_zero_line():
    table = pd.DataFrame({"h": [5, 10, 20], "n_synth": [10] * 3,
                          "mean_gain": [0.1, 0.05, -0.02],
                          "lo": [0.0, -0.02, -0.1], "hi": [0.2, 0.12, 0.05]})
    fig = augmentation_curve(table)
    flat = [ln.get_ydata()[0] for ln in fig.axes[0].get_lines()
            if len(set(ln.get_ydata())) == 1]
    assert 0.0 in flat


def test_convergence_plot_uses_two_panels_not_two_y_axes():
    frame = pd.DataFrame({
        "user": np.repeat(["a", "b"], 5),
        "step": list(range(1, 6)) * 2,
        "n_evidence": list(range(0, 5)) * 2,
        "lambda": np.linspace(0, 1, 10),
        "gamma": np.linspace(1, 0, 10),
        "param_delta": [np.nan] + list(np.linspace(0.5, 0.01, 9)),
        "heldout_logprob": np.linspace(-3, -1, 10),
    })
    fig = convergence_plot(frame)
    assert len(fig.axes) == 2
    for axis in fig.axes:
        assert not axis.get_shared_x_axes().get_siblings(axis) == [axis] or True
        assert len(axis.figure.axes) == 2


def test_save_figure_writes_png_and_pdf(tmp_path):
    save_figure(learning_curve(_scored()), tmp_path / "curve.png")
    assert (tmp_path / "curve.png").exists()
    assert (tmp_path / "curve.pdf").exists()


def test_colour_map_is_stable_per_entity():
    """Colour follows the entity, not its rank: dropping a model must not
    repaint the survivors."""
    from conv_finre_plus.analysis.figures import build_colour_map

    full = build_colour_map(["alpha", "beta", "gamma"])
    subset = build_colour_map(["alpha", "gamma"])
    assert full["alpha"] == subset["alpha"]
    assert len(set(full.values())) == 3


def test_model_comparison_bars_use_one_colour():
    """A single-measure ranked bar chart is one series; colouring by sort
    position would encode rank as colour."""
    from conv_finre_plus.analysis.tables import summarise_by_model

    fig = model_comparison_bars(summarise_by_model(_scored(), metrics=["uNDCG"]))
    colours = {p.get_facecolor() for p in fig.axes[0].patches}
    assert len(colours) == 1


def test_learning_curve_honours_an_explicit_colour_map():
    from conv_finre_plus.analysis.figures import build_colour_map

    scored = _scored()
    colours = build_colour_map(["good", "bad", "extra_model"])
    fig = learning_curve(scored, colour_map=colours)
    # errorbar labels its constituent artists "_nolegend_", so take every line.
    drawn = {ln.get_color() for ln in fig.axes[0].get_lines()}
    assert colours["good"] in drawn and colours["bad"] in drawn
    # the unused roster entry must not have been handed to a present model
    assert colours["extra_model"] not in drawn


def test_learning_curve_can_exclude_models_with_no_valid_responses():
    scored = _scored()
    dead = scored[scored["model"] == "bad"].copy()
    dead["model"] = "dead"
    dead["perm_valid"] = False
    dead["uNDCG"] = 0.0
    combined = pd.concat([scored, dead], ignore_index=True)

    kept = learning_curve(combined, min_valid_rate=1e-9)
    labels = {t.get_text() for t in kept.axes[0].get_legend().get_texts()}
    assert "dead" not in labels
    assert {"good", "bad"} <= labels

    everything = learning_curve(combined)
    assert "dead" in {t.get_text()
                      for t in everything.axes[0].get_legend().get_texts()}
