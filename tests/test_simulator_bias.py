import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.simulator_bias import (
    USER_STRATA,
    choice_position_profile,
    plausibility_vs_fidelity,
    stratified_fidelity,
    systematic_bias,
)

RANKS = {
    step: {"utility": ["A", "B", "C"], "momentum": ["C", "B", "A"],
           "safety": ["A", "C", "B"]}
    for step in range(1, 6)
}


def test_strata_names():
    assert USER_STRATA == ("risk_group", "experience_level", "regime",
                           "agrees_with_utility")


def test_choice_position_profile_of_always_top_utility():
    profile = choice_position_profile(["A"] * 5, RANKS)
    assert profile["utility_position"] == pytest.approx(0.0)
    assert profile["momentum_position"] == pytest.approx(1.0)


def test_choice_position_profile_of_always_top_momentum():
    profile = choice_position_profile(["C"] * 5, RANKS)
    assert profile["momentum_position"] == pytest.approx(0.0)
    assert profile["utility_position"] == pytest.approx(1.0)


def test_choice_position_profile_ignores_unknown_tickers():
    assert choice_position_profile(["Z"] * 5, RANKS)["n_scored"] == 0


def test_stratified_fidelity_reports_every_level():
    fidelity = pd.DataFrame({
        "user": [f"u{i}" for i in range(8)],
        "choice_accuracy": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]})
    covariates = pd.DataFrame({
        "user": [f"u{i}" for i in range(8)],
        "risk_group": ["low"] * 4 + ["high"] * 4,
        "experience_level": ["novice", "expert"] * 4})
    frame = stratified_fidelity(fidelity, covariates, metric="choice_accuracy",
                                strata=("risk_group", "experience_level"))
    assert set(frame["stratum"]) == {"risk_group", "experience_level"}
    assert set(frame[frame["stratum"] == "risk_group"]["level"]) == {"low", "high"}
    for column in ("mean", "lo", "hi", "n_users"):
        assert column in frame.columns


def test_stratified_fidelity_separates_the_groups():
    fidelity = pd.DataFrame({
        "user": [f"u{i}" for i in range(8)],
        "choice_accuracy": [0.1] * 4 + [0.9] * 4})
    covariates = pd.DataFrame({
        "user": [f"u{i}" for i in range(8)],
        "risk_group": ["low"] * 4 + ["high"] * 4})
    frame = stratified_fidelity(fidelity, covariates, metric="choice_accuracy",
                                strata=("risk_group",))
    assert frame[frame["level"] == "low"]["mean"].iloc[0] == pytest.approx(0.1)
    assert frame[frame["level"] == "high"]["mean"].iloc[0] == pytest.approx(0.9)


def test_stratified_fidelity_rejects_a_missing_stratum():
    with pytest.raises(ValueError, match="not a column"):
        stratified_fidelity(
            pd.DataFrame({"user": ["u0"], "choice_accuracy": [0.5]}),
            pd.DataFrame({"user": ["u0"]}),
            metric="choice_accuracy", strata=("nope",))


def _by_user(choice, n_users=6):
    return {f"u{i}": [choice] * 5 for i in range(n_users)}


def _ranks_by_user(n_users=6):
    return {f"u{i}": RANKS for i in range(n_users)}


def test_systematic_bias_detects_excess_rationality():
    """A simulator that always takes the utility-optimal asset while the human
    does not is over-rational."""
    frame = systematic_bias(_by_user("B"), _by_user("A"), _ranks_by_user())
    row = frame[frame["test"] == "excess_rationality"].iloc[0]
    assert row["diff"] < 0
    assert row["direction"] == "simulator_more_rational"
    assert row["p_value"] < 0.1


def test_systematic_bias_detects_excess_momentum():
    frame = systematic_bias(_by_user("A"), _by_user("C"), _ranks_by_user())
    assert frame[frame["test"] == "excess_momentum"].iloc[0]["direction"] == \
           "simulator_more_momentum"


def test_systematic_bias_detects_variance_collapse():
    human = {f"u{i}": ["A", "B", "C", "A", "B"][i % 3:] + ["A"] * (i % 3)
             for i in range(6)}
    collapsed = {f"u{i}": ["A"] * 5 for i in range(6)}
    frame = systematic_bias(human, collapsed, _ranks_by_user())
    row = frame[frame["test"] == "reduced_between_user_variance"].iloc[0]
    assert row["simulated"] < row["human"]
    assert row["direction"] == "simulator_less_diverse"


def test_systematic_bias_reports_all_four_tests():
    frame = systematic_bias(_by_user("A"), _by_user("A"), _ranks_by_user())
    assert set(frame["test"]) == {
        "excess_rationality", "excess_risk_aversion",
        "excess_momentum", "reduced_between_user_variance"}
    for column in ("human", "simulated", "diff", "p_value", "cohens_d", "direction"):
        assert column in frame.columns


def test_identical_trajectories_show_no_bias():
    frame = systematic_bias(_by_user("A"), _by_user("A"), _ranks_by_user())
    behavioural = frame[frame["test"] != "reduced_between_user_variance"]
    assert (behavioural["diff"].abs() < 1e-9).all()
    assert (behavioural["direction"] == "no_difference").all()


def test_plausibility_vs_fidelity_finds_a_positive_relationship():
    result = plausibility_vs_fidelity({f"u{i}": 1.0 + i for i in range(10)},
                                      {f"u{i}": 0.1 * i for i in range(10)})
    assert result["spearman"] == pytest.approx(1.0)
    assert result["lo"] <= result["spearman"] <= result["hi"]
    assert result["n_users"] == 10


def test_plausibility_vs_fidelity_finds_no_relationship():
    """The proposal's actual question: naturalness may not predict fidelity."""
    dialogue = {f"u{i}": v for i, v in enumerate([1, 5, 2, 4, 3, 5, 1, 2, 4, 3])}
    fidelity = {f"u{i}": 0.5 for i in range(10)}
    assert plausibility_vs_fidelity(dialogue, fidelity)["spearman"] == \
           pytest.approx(0.0, abs=1e-9)


def test_plausibility_vs_fidelity_needs_shared_users():
    with pytest.raises(ValueError, match="at least 3"):
        plausibility_vs_fidelity({"u1": 1.0}, {"u1": 1.0})
