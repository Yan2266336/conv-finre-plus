import pytest

from conv_finre_plus.analysis.portfolio import (
    ALLOCATION_POLICIES,
    cumulative_decision_utility,
    simulate_policy,
)

TICKERS = ["A", "B", "C"]


def test_policies_available():
    assert set(ALLOCATION_POLICIES) == {"top1", "rank_weighted"}


def test_top1_puts_everything_in_the_first_pick():
    assert ALLOCATION_POLICIES["top1"](["B", "A", "C"], TICKERS) == {"B": 1.0}


def test_rank_weighted_spreads_over_the_top_three():
    weights = ALLOCATION_POLICIES["rank_weighted"](["B", "A", "C"], TICKERS)
    assert set(weights) == {"B", "A", "C"}
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["B"] > weights["A"] > weights["C"]


def test_simulate_policy_compounds_returns():
    ranks = {1: ["A", "B", "C"], 2: ["A", "B", "C"]}
    returns = {1: {"A": 0.10, "B": 0.0, "C": 0.0},
               2: {"A": 0.10, "B": 0.0, "C": 0.0}}
    result = simulate_policy(ranks, returns, policy="top1")
    assert result["cumulative_return"] == pytest.approx(1.10 * 1.10 - 1.0)
    assert result["n_steps"] == 2


def test_simulate_policy_reports_drawdown():
    ranks = {1: ["A"], 2: ["A"], 3: ["A"]}
    returns = {1: {"A": 0.5}, 2: {"A": -0.5}, 3: {"A": 0.1}}
    assert simulate_policy(ranks, returns, policy="top1")["max_drawdown"] > 0.4


def test_turnover_is_zero_when_the_pick_never_changes():
    ranks = {1: ["A", "B"], 2: ["A", "B"], 3: ["A", "B"]}
    returns = {s: {"A": 0.0, "B": 0.0} for s in (1, 2, 3)}
    assert simulate_policy(ranks, returns, "top1")["turnover"] == pytest.approx(0.0)


def test_turnover_is_maximal_when_the_pick_always_changes():
    ranks = {1: ["A", "B"], 2: ["B", "A"], 3: ["A", "B"]}
    returns = {s: {"A": 0.0, "B": 0.0} for s in (1, 2, 3)}
    assert simulate_policy(ranks, returns, "top1")["turnover"] == pytest.approx(1.0)


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="unknown policy"):
        simulate_policy({1: ["A"]}, {1: {"A": 0.0}}, policy="yolo")


def test_cumulative_decision_utility_sums_the_weighted_utility():
    ranks = {1: ["A", "B"], 2: ["B", "A"]}
    scores = {1: {"A": 1.0, "B": 0.0}, 2: {"A": 0.0, "B": 2.0}}
    assert cumulative_decision_utility(ranks, scores, "top1") == pytest.approx(3.0)
