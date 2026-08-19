import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.figures import difference_vs_mean_plot
from conv_finre_plus.analysis.metrics_sim import (
    SIGNATURE_DIMENSIONS,
    diagnostic_signature,
    history_gain_pattern,
    signature_agreement,
)


def _scored(utility, momentum, safety, model="m1"):
    return pd.DataFrame({
        "model": [model] * 5,
        "user_id": [f"u{i}" for i in range(5)],
        "EAS_utility": [utility] * 5,
        "EAS_momentum": [momentum] * 5,
        "EAS_safety": [safety] * 5,
    })


def test_signature_dimensions():
    assert SIGNATURE_DIMENSIONS == ("EAS_utility", "EAS_momentum", "EAS_safety")


def test_diagnostic_signature_averages_per_model():
    signature = diagnostic_signature(_scored(0.8, 0.2, 0.5))
    assert signature["m1"]["EAS_utility"] == pytest.approx(0.8)
    assert signature["m1"]["EAS_momentum"] == pytest.approx(0.2)


def test_diagnostic_signature_covers_multiple_models():
    frame = pd.concat([_scored(0.8, 0.2, 0.5, "m1"),
                       _scored(0.2, 0.8, 0.1, "m2")], ignore_index=True)
    assert set(diagnostic_signature(frame)) == {"m1", "m2"}


def test_signature_agreement_of_identical_profiles_is_perfect():
    signature = diagnostic_signature(_scored(0.8, 0.2, 0.5))
    row = signature_agreement(signature, dict(signature)).iloc[0]
    assert row["cosine_similarity"] == pytest.approx(1.0)
    assert row["euclidean_distance"] == pytest.approx(0.0)


def test_signature_agreement_detects_a_different_profile():
    human = diagnostic_signature(_scored(0.8, 0.2, 0.5))
    simulated = diagnostic_signature(_scored(0.2, 0.8, 0.1))
    row = signature_agreement(human, simulated).iloc[0]
    assert row["cosine_similarity"] < 0.9
    assert row["euclidean_distance"] > 0.5
    assert row["delta_EAS_utility"] == pytest.approx(-0.6)


def test_signature_agreement_only_covers_shared_models():
    human = diagnostic_signature(_scored(0.8, 0.2, 0.5, "m1"))
    simulated = diagnostic_signature(_scored(0.8, 0.2, 0.5, "m2"))
    assert len(signature_agreement(human, simulated)) == 0


def test_history_gain_pattern_measures_the_lift_over_the_baseline():
    table = pd.DataFrame({
        "model": ["m1"] * 3,
        "condition_name": ["market_only", "onboarding_only", "full"],
        "mean": [0.5, 0.6, 0.8]})
    pattern = history_gain_pattern(table, baseline_condition="market_only")
    assert pattern["m1"]["onboarding_only"] == pytest.approx(0.1)
    assert pattern["m1"]["full"] == pytest.approx(0.3)
    assert "market_only" not in pattern["m1"]


def test_history_gain_pattern_rejects_a_missing_baseline():
    table = pd.DataFrame({"model": ["m1"], "condition_name": ["full"], "mean": [0.8]})
    with pytest.raises(ValueError, match="baseline condition"):
        history_gain_pattern(table, baseline_condition="market_only")


def test_difference_vs_mean_plot_draws_the_bias_line():
    a = {"m1": 0.9, "m2": 0.7, "m3": 0.5, "m4": 0.3}
    b = {"m1": 0.8, "m2": 0.65, "m3": 0.5, "m4": 0.35}
    axis = difference_vs_mean_plot(a, b, "human", "simulated").axes[0]
    assert axis.get_xlabel() and axis.get_ylabel()
    horizontals = [ln for ln in axis.get_lines()
                   if len(set(np.round(ln.get_ydata(), 12))) == 1]
    assert len(horizontals) >= 3        # zero, bias, and two limits of agreement


def test_difference_vs_mean_plot_marks_every_model():
    a = {"m1": 0.9, "m2": 0.7, "m3": 0.5}
    assert len(difference_vs_mean_plot(a, dict(a), "h", "s").axes[0].collections) >= 1


def test_difference_vs_mean_plot_needs_shared_models():
    with pytest.raises(ValueError, match="at least 2"):
        difference_vs_mean_plot({"m1": 1.0}, {"m2": 1.0}, "a", "b")
