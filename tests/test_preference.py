import json
import os

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import (
    SIGN_BOUNDS,
    build_trajectory,
    estimate_preference,
    fit_loo_priors,
    fit_map,
    hit_rate,
    negative_log_likelihood,
)

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"


def _load_selections(name_fragment):
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if name_fragment in fn:
            with open(os.path.join(TRAJ_DIR, fn)) as f:
                return json.load(f)["selections"]
    raise AssertionError(f"no trajectory for {name_fragment}")


@pytest.fixture(scope="module")
def tape():
    return build_tape_from_raw_json(RAW)


@pytest.fixture(scope="module")
def yan(tape):
    return build_trajectory(tape, _load_selections("Yan Wang"), tape.tickers)


@pytest.fixture(scope="module")
def zhuohan(tape):
    return build_trajectory(tape, _load_selections("Zhuohan Xie"), tape.tickers)


def test_sign_bounds():
    assert SIGN_BOUNDS["constrained"] == ((0.0, 20.0), (0.0, 20.0))
    assert SIGN_BOUNDS["free"] == ((-20.0, 20.0), (-20.0, 20.0))


def test_trajectory_has_one_observation_per_step(yan):
    assert len(yan) == 23
    assert [o.step for o in yan] == list(range(1, 24))
    assert all(0 <= o.chosen_idx < 10 for o in yan)


def test_nll_is_finite_and_positive(yan):
    value = negative_log_likelihood(yan, 0.0, 0.0)
    assert np.isfinite(value) and value > 0


def test_oracle_constrained_reproduces_known_values(yan):
    """Yan Wang's published DNA is lambda~0.228, gamma~0.133."""
    lam, gam = fit_map(yan, prior=(0.0, 0.0), precision=0.01, sign="constrained")
    assert lam == pytest.approx(0.228, abs=0.02)
    assert gam == pytest.approx(0.133, abs=0.02)
    assert hit_rate(yan, lam, gam) == pytest.approx(0.5652, abs=0.01)


def test_constrained_fit_collapses_for_degenerate_user(zhuohan):
    lam, gam = fit_map(zhuohan, sign="constrained")
    assert lam == pytest.approx(0.0, abs=1e-6)
    assert gam == pytest.approx(0.0, abs=1e-6)


def test_free_fit_escapes_the_corner_for_degenerate_user(zhuohan):
    lam, gam = fit_map(zhuohan, sign="free")
    assert not (abs(lam) < 1e-6 and abs(gam) < 1e-6)
    assert gam < 0.0
    assert negative_log_likelihood(zhuohan, lam, gam) < negative_log_likelihood(
        zhuohan, 0.0, 0.0
    )


def test_prefix_only_at_step_1_uses_prior(yan):
    est = estimate_preference("prefix_only", "constrained", yan, step_t=1)
    assert est.n_evidence_steps == 0
    assert est.lambda_value == pytest.approx(0.0)
    assert est.gamma_value == pytest.approx(0.0)


def test_questionnaire_prior_at_step_1_returns_the_prior(yan):
    est = estimate_preference(
        "questionnaire_prior", "constrained", yan, step_t=1, prior=(0.4, 0.2)
    )
    assert est.n_evidence_steps == 0
    assert est.lambda_value == pytest.approx(0.4)
    assert est.gamma_value == pytest.approx(0.2)


def test_questionnaire_only_ignores_behaviour(yan):
    est = estimate_preference(
        "questionnaire_only", "constrained", yan, step_t=20, prior=(0.4, 0.2)
    )
    assert est.n_evidence_steps == 0
    assert (est.lambda_value, est.gamma_value) == pytest.approx((0.4, 0.2))


def test_prefix_only_uses_only_earlier_steps(yan):
    assert estimate_preference(
        "prefix_only", "constrained", yan, step_t=5).n_evidence_steps == 4


def test_oracle_uses_all_steps(yan):
    assert estimate_preference(
        "oracle", "constrained", yan, step_t=3).n_evidence_steps == 23


def test_unknown_protocol_raises(yan):
    with pytest.raises(ValueError, match="unknown protocol"):
        estimate_preference("magic", "constrained", yan, step_t=1)


def test_unknown_sign_raises(yan):
    with pytest.raises(ValueError, match="unknown sign"):
        fit_map(yan, sign="sideways")


def test_multi_start_is_deterministic(zhuohan):
    assert fit_map(zhuohan, sign="free") == fit_map(zhuohan, sign="free")


def test_loo_priors_exclude_the_target_user():
    feats = pd.DataFrame(
        {"risk_attitude": [0.0, 0.5, 1.0, 0.25],
         "crash_reaction": [0.0, 0.5, 1.0, 0.75]},
        index=["a", "b", "c", "d"],
    )
    oracle = {"a": (0.0, 0.0), "b": (0.5, 0.5), "c": (1.0, 1.0), "d": (0.25, 0.75)}
    priors = fit_loo_priors(feats, oracle)
    assert set(priors) == {"a", "b", "c", "d"}
    for lam, gam in priors.values():
        assert np.isfinite(lam) and np.isfinite(gam)
    assert priors["c"][0] != pytest.approx(1.0, abs=1e-9)


def test_loo_priors_need_at_least_two_users():
    feats = pd.DataFrame({"risk_attitude": [0.5]}, index=["only"])
    with pytest.raises(ValueError, match="at least 2 users"):
        fit_loo_priors(feats, {"only": (0.1, 0.1)})
