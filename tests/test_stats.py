import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.stats import (
    benjamini_hochberg,
    clustered_bootstrap_ci,
    cohens_d,
    mixed_effects_or_fallback,
    paired_permutation_test,
    rank_agreement,
    rank_agreement_ci,
)


def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(0.5, 0.1, 200)
    clusters = np.repeat(np.arange(20), 10)
    mean, lo, hi = clustered_bootstrap_ci(values, clusters, seed=1)
    assert lo < mean < hi
    assert mean == pytest.approx(values.mean())


def test_bootstrap_ci_is_deterministic():
    values = np.linspace(0, 1, 100)
    clusters = np.repeat(np.arange(10), 10)
    assert clustered_bootstrap_ci(values, clusters, seed=3) == \
           clustered_bootstrap_ci(values, clusters, seed=3)


def test_clustered_ci_is_wider_than_naive_when_clusters_are_correlated():
    """The whole reason for clustering: within-user correlation inflates
    the naive interval's confidence."""
    rng = np.random.default_rng(2)
    user_effect = rng.normal(0, 1.0, 20)
    values = np.repeat(user_effect, 10) + rng.normal(0, 0.01, 200)
    clusters = np.repeat(np.arange(20), 10)
    _, lo_c, hi_c = clustered_bootstrap_ci(values, clusters, seed=1)
    _, lo_n, hi_n = clustered_bootstrap_ci(values, np.arange(200), seed=1)
    assert (hi_c - lo_c) > (hi_n - lo_n)


def test_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        clustered_bootstrap_ci([1.0, 2.0], [0], seed=0)


def test_bootstrap_rejects_empty_input():
    with pytest.raises(ValueError, match="must not be empty"):
        clustered_bootstrap_ci([], [], seed=0)


def test_permutation_test_finds_no_effect_when_there_is_none():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 100)
    clusters = np.repeat(np.arange(10), 10)
    diff, p = paired_permutation_test(a, a.copy(), clusters, n_perm=2000, seed=1)
    assert diff == pytest.approx(0.0)
    assert p > 0.5


def test_permutation_test_finds_a_large_effect():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.05, 200)
    clusters = np.repeat(np.arange(20), 10)
    diff, p = paired_permutation_test(a, a + 1.0, clusters, n_perm=2000, seed=1)
    assert diff == pytest.approx(-1.0, abs=1e-9)
    assert p < 0.01


def test_permutation_test_is_deterministic():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    clusters = np.repeat(np.arange(5), 10)
    assert paired_permutation_test(a, b, clusters, n_perm=500, seed=7) == \
           paired_permutation_test(a, b, clusters, n_perm=500, seed=7)


def test_benjamini_hochberg_controls_the_family():
    rejected, qvalues = benjamini_hochberg(
        np.array([0.001, 0.01, 0.03, 0.2, 0.9]), alpha=0.05)
    assert rejected[0] and rejected[1]
    assert not rejected[-1]
    assert np.all(np.diff(np.sort(qvalues)) >= -1e-12)


def test_benjamini_hochberg_rejects_nothing_when_all_are_null():
    rejected, _ = benjamini_hochberg(np.full(10, 0.6), alpha=0.05)
    assert not rejected.any()


def test_q_values_never_fall_below_p_values():
    p = np.array([0.001, 0.02, 0.04, 0.3])
    _, q = benjamini_hochberg(p)
    assert np.all(q >= p - 1e-12)


def test_rank_agreement_of_identical_orderings_is_one():
    a = {"m1": 0.9, "m2": 0.5, "m3": 0.1}
    result = rank_agreement(a, dict(a))
    assert result["kendall_tau"] == pytest.approx(1.0)
    assert result["spearman_rho"] == pytest.approx(1.0)


def test_rank_agreement_of_reversed_orderings_is_minus_one():
    a = {"m1": 0.9, "m2": 0.5, "m3": 0.1}
    b = {"m1": 0.1, "m2": 0.5, "m3": 0.9}
    assert rank_agreement(a, b)["kendall_tau"] == pytest.approx(-1.0)


def test_rank_agreement_needs_common_models():
    with pytest.raises(ValueError, match="at least 2"):
        rank_agreement({"m1": 1.0}, {"m2": 1.0})


def test_rank_agreement_ci_returns_intervals():
    a = {f"u{i}": {"m1": 0.9 + 0.01 * i, "m2": 0.4, "m3": 0.1} for i in range(10)}
    b = {f"u{i}": {"m1": 0.8, "m2": 0.5, "m3": 0.2} for i in range(10)}
    result = rank_agreement_ci(a, b, n_boot=200, seed=0)
    for key in ("kendall_tau", "spearman_rho"):
        point, lo, hi = result[key]
        assert lo <= point <= hi


def test_cohens_d_of_identical_samples_is_zero():
    x = np.array([1.0, 2.0, 3.0])
    assert cohens_d(x, x) == pytest.approx(0.0)


def test_cohens_d_sign_follows_the_first_argument():
    assert cohens_d(np.array([2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0])) > 0


def test_mixed_effects_falls_back_cleanly_without_statsmodels():
    frame = pd.DataFrame({"score": np.linspace(0, 1, 40),
                          "model": ["a", "b"] * 20,
                          "user": np.repeat(np.arange(10), 4)})
    result = mixed_effects_or_fallback(frame, "score ~ model", group_col="user")
    assert "fallback" in result
    if result["fallback"]:
        assert "clustered_ci" in result
        assert "statsmodels" in result["reason"]


def test_permutation_plus_one_never_returns_zero():
    """F9 / Ruling R13: (b+1)/(n_perm+1) on request; the default is unchanged."""
    a = np.arange(24, dtype=float)
    clusters = [f"u{i}" for i in range(24)]
    diff, p_default = paired_permutation_test(a + 5.0, a, clusters, n_perm=999, seed=3)
    _, p_plus = paired_permutation_test(a + 5.0, a, clusters, n_perm=999, seed=3,
                                        plus_one=True)
    assert diff == pytest.approx(5.0)
    assert p_default == 0.0
    assert p_plus == pytest.approx(1 / 1000)
    x = np.array([0.3, -0.2, 0.5, 0.1, -0.4, 0.2])
    cl = [f"u{i}" for i in range(6)]
    _, p0 = paired_permutation_test(x, np.zeros(6), cl, n_perm=500, seed=1)
    _, p1 = paired_permutation_test(x, np.zeros(6), cl, n_perm=500, seed=1, plus_one=True)
    assert p1 == pytest.approx((p0 * 500 + 1) / 501)
