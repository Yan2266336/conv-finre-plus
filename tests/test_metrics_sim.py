import pytest

from conv_finre_plus.analysis.metrics_sim import (
    benchmark_fidelity,
    diversity_fidelity,
    dtw_distance,
    outcome_fidelity,
    preference_fidelity,
    temporal_fidelity,
)


def test_identical_choices_have_perfect_outcome_fidelity():
    choices = ["A", "B", "A", "C"]
    result = outcome_fidelity(choices, list(choices))
    assert result["choice_accuracy"] == pytest.approx(1.0)
    assert result["js_divergence"] == pytest.approx(0.0, abs=1e-12)


def test_disjoint_choices_have_zero_accuracy_and_max_divergence():
    result = outcome_fidelity(["A", "A", "A"], ["B", "B", "B"])
    assert result["choice_accuracy"] == pytest.approx(0.0)
    assert result["js_divergence"] == pytest.approx(1.0, abs=1e-6)


def test_outcome_fidelity_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        outcome_fidelity(["A"], ["A", "B"])


def test_preference_fidelity_of_identical_parameters_is_perfect():
    params = {"u1": (0.2, 0.1), "u2": (0.5, -0.3), "u3": (1.0, 0.4)}
    result = preference_fidelity(params, dict(params))
    assert result["lambda_rmse"] == pytest.approx(0.0)
    assert result["gamma_rmse"] == pytest.approx(0.0)
    assert result["lambda_spearman"] == pytest.approx(1.0)
    assert result["risk_group_agreement"] == pytest.approx(1.0)


def test_preference_fidelity_detects_a_constant_bias():
    human = {"u1": (0.2, 0.1), "u2": (0.5, 0.2), "u3": (0.8, 0.3)}
    sim = {u: (l + 0.5, g) for u, (l, g) in human.items()}
    result = preference_fidelity(human, sim)
    assert result["lambda_rmse"] == pytest.approx(0.5)
    assert result["lambda_spearman"] == pytest.approx(1.0)   # ordering preserved


def test_preference_fidelity_needs_shared_users():
    with pytest.raises(ValueError, match="at least 2"):
        preference_fidelity({"u1": (0.1, 0.1)}, {"u2": (0.1, 0.1)})


def test_temporal_fidelity_of_identical_trajectories():
    choices = ["A", "A", "B", "B", "C"]
    result = temporal_fidelity(choices, list(choices), [0.01, -0.02, 0.03, -0.01, 0.0])
    assert result["switch_rate_gap"] == pytest.approx(0.0)
    assert result["dtw_distance"] == pytest.approx(0.0)


def test_temporal_fidelity_detects_a_stickier_simulator():
    result = temporal_fidelity(["A", "B", "C", "A", "B"], ["A"] * 5, [0.0] * 5)
    assert result["switch_rate_human"] == pytest.approx(1.0)
    assert result["switch_rate_sim"] == pytest.approx(0.0)
    assert result["switch_rate_gap"] == pytest.approx(1.0)


def test_dtw_of_identical_sequences_is_zero():
    assert dtw_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)


def test_dtw_is_symmetric():
    a, b = [1.0, 3.0, 2.0], [1.0, 2.0, 4.0]
    assert dtw_distance(a, b) == pytest.approx(dtw_distance(b, a))


def test_dtw_tolerates_time_warping():
    assert dtw_distance([1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0, 3.0]) == pytest.approx(0.0)


def test_diversity_fidelity_detects_a_collapsed_simulator():
    """The failure mode the proposal warns about: every synthetic user alike."""
    human = {"u1": ["A", "B", "C"], "u2": ["B", "C", "A"], "u3": ["C", "A", "B"]}
    collapsed = {"u1": ["A", "A", "A"], "u2": ["A", "A", "A"], "u3": ["A", "A", "A"]}
    result = diversity_fidelity(human, collapsed)
    assert result["entropy_sim"] < result["entropy_human"]
    assert result["variance_ratio"] < 1.0


def test_diversity_fidelity_of_identical_populations():
    population = {"u1": ["A", "B"], "u2": ["B", "C"], "u3": ["C", "A"]}
    result = diversity_fidelity(population, {k: list(v) for k, v in population.items()})
    assert result["entropy_gap"] == pytest.approx(0.0)
    assert result["variance_ratio"] == pytest.approx(1.0)


def test_benchmark_fidelity_of_identical_rankings_is_perfect():
    scores = {"m1": 0.9, "m2": 0.7, "m3": 0.4}
    result = benchmark_fidelity(scores, dict(scores))
    assert result["kendall_tau"] == pytest.approx(1.0)
    assert result["pairwise_winner_agreement"] == pytest.approx(1.0)
    assert result["effect_size_correlation"] == pytest.approx(1.0)


def test_benchmark_fidelity_of_reversed_rankings():
    a = {"m1": 0.9, "m2": 0.7, "m3": 0.4}
    b = {"m1": 0.4, "m2": 0.7, "m3": 0.9}
    result = benchmark_fidelity(a, b)
    assert result["kendall_tau"] == pytest.approx(-1.0)
    assert result["pairwise_winner_agreement"] == pytest.approx(0.0)


def test_benchmark_fidelity_partial_agreement():
    a = {"m1": 0.9, "m2": 0.7, "m3": 0.4}
    b = {"m1": 0.9, "m2": 0.4, "m3": 0.7}     # last two swapped
    assert benchmark_fidelity(a, b)["pairwise_winner_agreement"] == pytest.approx(2 / 3)


def test_benchmark_fidelity_needs_shared_models():
    with pytest.raises(ValueError, match="at least 2"):
        benchmark_fidelity({"m1": 1.0}, {"m2": 1.0})
