import json
import os

import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory
from conv_finre_plus.datasets.labels import LabelBuilder, questionnaire_ordinal_scores

from participants import real_name

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"


def _selections(fragment):
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if fragment in fn:
            with open(os.path.join(TRAJ_DIR, fn), encoding="utf-8") as f:
                return json.load(f)["selections"]
    raise AssertionError(fragment)


@pytest.fixture(scope="module")
def tape():
    return build_tape_from_raw_json(RAW)


@pytest.fixture(scope="module")
def traj(tape):
    return build_trajectory(tape, _selections(real_name("User_0")), tape.tickers)


def _builder(tape, traj, **kwargs):
    kwargs.setdefault("pref_protocol", "oracle")
    kwargs.setdefault("utility_model", "primary")
    kwargs.setdefault("prior", (0.0, 0.0))
    return LabelBuilder(tape=tape, tickers=tape.tickers, trajectory=traj, **kwargs)


def test_oracle_labels_match_the_published_file(tape, traj):
    labels = _builder(tape, traj).for_step(1)
    assert labels["utility_rank"] == [
        "TSLA", "MRK", "AMZN", "VZ", "MMM", "SPG", "LIN", "XOM", "PG", "JPM"]
    assert labels["momentum_rank"] == [
        "TSLA", "MRK", "AMZN", "MMM", "SPG", "VZ", "LIN", "JPM", "XOM", "PG"]
    assert labels["safety_rank"] == [
        "LIN", "VZ", "PG", "XOM", "AMZN", "MRK", "JPM", "SPG", "TSLA", "MMM"]
    assert labels["lambda_constrained"] == pytest.approx(0.2282, abs=0.02)
    assert labels["gamma_constrained"] == pytest.approx(0.1330, abs=0.02)


def test_labels_carry_both_signs(tape, traj):
    labels = _builder(tape, traj).for_step(1)
    for key in ("lambda_constrained", "gamma_constrained",
                "lambda_free", "gamma_free"):
        assert key in labels


def test_scores_bracket_u_best_and_u_worst(tape, traj):
    labels = _builder(tape, traj).for_step(1)
    values = list(labels["revealed_scores"].values())
    assert labels["u_best"] == pytest.approx(max(values))
    assert labels["u_worst"] == pytest.approx(min(values))
    assert labels["u_best"] > labels["u_worst"]


def test_every_rank_is_a_permutation(tape, traj):
    labels = _builder(tape, traj).for_step(5)
    for key in ("utility_rank", "revealed_rank", "momentum_rank", "safety_rank"):
        assert sorted(labels[key]) == sorted(tape.tickers)


def test_user_choice_comes_from_the_trajectory(tape, traj):
    selections = {int(s["step"]): s["asset"] for s in _selections(real_name("User_0"))}
    builder = _builder(tape, traj)
    for step in (1, 7, 23):
        assert builder.for_step(step)["user_choice"] == selections[step]


def test_prefix_only_labels_change_with_the_step(tape, traj):
    builder = _builder(tape, traj, pref_protocol="prefix_only")
    early, late = builder.for_step(2), builder.for_step(20)
    assert early["n_evidence_steps"] == 1
    assert late["n_evidence_steps"] == 19
    assert (early["lambda_constrained"], early["gamma_constrained"]) != (
        late["lambda_constrained"], late["gamma_constrained"])


def test_prefix_only_at_step_1_has_no_evidence(tape, traj):
    labels = _builder(tape, traj, pref_protocol="prefix_only").for_step(1)
    assert labels["n_evidence_steps"] == 0
    assert labels["lambda_constrained"] == pytest.approx(0.0)


def test_informed_prior_at_step_1_uses_the_prior(tape, traj):
    labels = _builder(tape, traj, pref_protocol="informed_prior",
                      prior=(0.4, 0.2)).for_step(1)
    assert labels["lambda_constrained"] == pytest.approx(0.4)
    assert labels["gamma_constrained"] == pytest.approx(0.2)


def test_oracle_parameters_are_identical_across_steps(tape, traj):
    builder = _builder(tape, traj)
    a, b = builder.for_step(2), builder.for_step(20)
    assert a["lambda_constrained"] == pytest.approx(b["lambda_constrained"])


def test_vol_utility_model_changes_the_scores(tape, traj):
    primary = _builder(tape, traj, utility_model="primary").for_step(1)
    vol = _builder(tape, traj, utility_model="vol").for_step(1)
    assert primary["utility_scores"] != vol["utility_scores"]


def test_questionnaire_ordinal_does_no_inverse_optimization(tape, traj):
    labels = _builder(tape, traj, utility_model="questionnaire_ordinal",
                      questionnaire_score=0.7).for_step(1)
    assert labels["lambda_constrained"] == 0.0
    assert labels["gamma_constrained"] == 0.0
    assert labels["lambda_free"] == 0.0
    assert labels["n_evidence_steps"] == 0
    assert sorted(labels["utility_rank"]) == sorted(tape.tickers)


def test_questionnaire_ordinal_requires_a_score(tape, traj):
    with pytest.raises(ValueError, match="questionnaire_score"):
        _builder(tape, traj, utility_model="questionnaire_ordinal").for_step(1)


def test_high_risk_score_favours_return(tape):
    snapshot = tape.snapshot(1)
    tickers = sorted(snapshot)
    risky = questionnaire_ordinal_scores(snapshot, tickers, 1.0)
    safe = questionnaire_ordinal_scores(snapshot, tickers, 0.0)
    assert snapshot[max(risky, key=risky.get)].mu > snapshot[max(safe, key=safe.get)].mu


def test_for_step_is_cached(tape, traj):
    """Prefix protocols are expensive; the same step must not refit."""
    builder = _builder(tape, traj, pref_protocol="prefix_only")
    first = builder.for_step(10)
    assert builder.for_step(10) is first
