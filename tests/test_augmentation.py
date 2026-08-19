import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.augmentation import (
    augmentation_gain,
    model_scores_by_user,
    ranking_from_users,
)


def _by_user(n_users=20, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    truth = {"m1": 0.9, "m2": 0.7, "m3": 0.5, "m4": 0.3}
    return {f"u{i}": {m: v + rng.normal(0, noise) for m, v in truth.items()}
            for i in range(n_users)}


def test_model_scores_by_user_averages_over_steps():
    frame = pd.DataFrame({
        "model": ["m1", "m1", "m2", "m2"],
        "user_id": ["u1", "u1", "u1", "u1"],
        "uNDCG": [0.8, 1.0, 0.4, 0.6],
    })
    result = model_scores_by_user(frame, metric="uNDCG")
    assert result["u1"]["m1"] == pytest.approx(0.9)
    assert result["u1"]["m2"] == pytest.approx(0.5)


def test_ranking_from_users_averages_the_chosen_subset():
    by_user = {"u1": {"m1": 1.0}, "u2": {"m1": 0.0}}
    assert ranking_from_users(by_user, ["u1", "u2"])["m1"] == pytest.approx(0.5)
    assert ranking_from_users(by_user, ["u1"])["m1"] == pytest.approx(1.0)


def test_gain_is_small_when_synthetic_users_match_the_human_reference():
    frame = augmentation_gain(_by_user(20, 0.15, 1), _by_user(20, 0.15, 2),
                              h_values=[5], n_synth=10, n_repeats=40, seed=0)
    assert len(frame) == 1
    assert abs(float(frame["mean_gain"].iloc[0])) < 0.5


def test_biased_synthetic_users_produce_negative_gain():
    """A simulator that inverts the model ordering must show as harmful."""
    inverted = {u: {m: -v for m, v in scores.items()}
                for u, scores in _by_user(20, 0.05, 3).items()}
    frame = augmentation_gain(_by_user(20, 0.05, 1), inverted,
                              h_values=[5], n_synth=20, n_repeats=40, seed=0)
    assert float(frame["mean_gain"].iloc[0]) < 0.0


def test_gain_frame_has_one_row_per_h():
    frame = augmentation_gain(_by_user(20, 0.1, 1), _by_user(20, 0.1, 2),
                              h_values=[5, 10], n_synth=5, n_repeats=20, seed=0)
    assert list(frame["h"]) == [5, 10]
    for column in ("h", "n_synth", "mean_gain", "lo", "hi",
                   "tau_human_only", "tau_augmented"):
        assert column in frame.columns


def test_gain_is_deterministic_given_a_seed():
    human, synthetic = _by_user(20, 0.1, 1), _by_user(20, 0.1, 2)
    a = augmentation_gain(human, synthetic, [5], 5, n_repeats=20, seed=4)
    b = augmentation_gain(human, synthetic, [5], 5, n_repeats=20, seed=4)
    pd.testing.assert_frame_equal(a, b)


def test_h_larger_than_the_cohort_raises():
    with pytest.raises(ValueError, match="exceeds"):
        augmentation_gain(_by_user(5, 0.1, 1), _by_user(5, 0.1, 2),
                          [50], 5, n_repeats=5, seed=0)
