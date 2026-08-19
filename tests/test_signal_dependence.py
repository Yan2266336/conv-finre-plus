import json
import os

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.signal_dependence import (
    REFERENCE_RANKERS,
    personalisation_curve,
    reference_ranker_scores,
    signal_dependence,
    step_market_profile,
    utility_momentum_agreement,
)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import (
    build_trajectory, fit_loo_population_priors, fit_map,
)

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"


@pytest.fixture(scope="module")
def tape():
    return build_tape_from_raw_json(RAW)


@pytest.fixture(scope="module")
def trajectories(tape):
    out = {}
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if fn.startswith("run_summary_"):
            name = fn.rsplit(" - ", 1)[-1].removesuffix(".json")
            with open(os.path.join(TRAJ_DIR, fn), encoding="utf-8") as f:
                out[name] = build_trajectory(
                    tape, json.load(f)["selections"], tape.tickers)
    return out


@pytest.fixture(scope="module")
def params(trajectories):
    return {u: fit_map(t, sign="free") for u, t in trajectories.items()}


@pytest.fixture(scope="module")
def priors(params):
    return fit_loo_population_priors(params)


@pytest.fixture(scope="module")
def agreement(tape, params):
    return utility_momentum_agreement(tape, params)


def test_market_profile_has_one_row_per_step(tape):
    frame = step_market_profile(tape)
    assert len(frame) == tape.n_steps
    for column in ("step", "date", "mean_mu", "sd_mu", "mean_mdd", "mean_vol"):
        assert column in frame.columns


def test_market_profile_shows_variation_within_the_window(tape):
    """A within-window analysis is only possible if the window varies at all."""
    frame = step_market_profile(tape)
    assert frame["mean_mu"].min() < 0 < frame["mean_mu"].max()
    assert frame["mean_mdd"].max() > 2 * frame["mean_mdd"].min()


def test_agreement_has_one_row_per_user_step(tape, agreement, params):
    assert len(agreement) == tape.n_steps * len(params)
    for column in ("step", "user", "tau_reference_vs_momentum"):
        assert column in agreement.columns
    assert agreement["tau_reference_vs_momentum"].between(-1, 1).all()


def test_agreement_varies_across_steps(agreement):
    """The whole analysis rests on this: if momentum were always an equally
    good shortcut there would be nothing to condition on."""
    per_step = agreement.groupby("step")["tau_reference_vs_momentum"].mean()
    assert per_step.max() - per_step.min() > 0.3


def test_reference_rankers_available():
    assert REFERENCE_RANKERS == ("oracle_reference", "pure_momentum",
                                 "pure_safety", "random")


def test_oracle_reference_ranker_scores_one(tape, params):
    frame = reference_ranker_scores(tape, params, "oracle_reference")
    assert frame["uNDCG"].min() > 0.999


def test_random_ranker_scores_below_the_oracle(tape, params):
    oracle = reference_ranker_scores(tape, params, "oracle_reference")
    random = reference_ranker_scores(tape, params, "random", seed=0)
    assert random["uNDCG"].mean() < oracle["uNDCG"].mean()


def test_reference_ranker_is_deterministic(tape, params):
    a = reference_ranker_scores(tape, params, "random", seed=3)
    b = reference_ranker_scores(tape, params, "random", seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_unknown_ranker_raises(tape, params):
    with pytest.raises(ValueError, match="unknown reference ranker"):
        reference_ranker_scores(tape, params, "clairvoyant")


def test_pure_momentum_ranker_depends_on_the_agreement(tape, params, agreement):
    """Constructed control: a momentum chaser must score high exactly when the
    reference and momentum views coincide, and be flagged for it."""
    scored = reference_ranker_scores(tape, params, "pure_momentum")
    row = signal_dependence(scored, agreement)
    row = row[row["model"] == "pure_momentum"].iloc[0]
    assert row["depends_on_momentum"]        # bootstrap CI excludes zero
    assert row["slope_lo"] > 0.0
    assert row["spearman"] > 0.5


def test_the_two_controls_bracket_the_diagnostic(tape, params, agreement):
    """The slope is only readable relative to its anchors: a true tracker sits
    at zero, a momentum chaser clearly above it, random in between."""
    scored = pd.concat([
        reference_ranker_scores(tape, params, r)
        for r in ("oracle_reference", "pure_momentum", "random")
    ], ignore_index=True)
    result = signal_dependence(scored, agreement).set_index("model")
    assert result.loc["pure_momentum", "slope"] > \
           result.loc["random", "slope"] > \
           result.loc["oracle_reference", "slope"] - 0.05
    assert not result.loc["oracle_reference", "depends_on_momentum"]
    assert not result.loc["random", "depends_on_momentum"]


def test_oracle_reference_ranker_is_flat(tape, params, agreement):
    """The other end of the control: a true utility tracker scores 1.0 whatever
    momentum is doing, so its slope is zero."""
    scored = reference_ranker_scores(tape, params, "oracle_reference")
    row = signal_dependence(scored, agreement).iloc[0]
    assert abs(row["slope"]) < 0.05


def test_signal_dependence_reports_clustered_intervals(tape, params, agreement):
    scored = reference_ranker_scores(tape, params, "pure_momentum")
    row = signal_dependence(scored, agreement, seed=1).iloc[0]
    for column in ("slope", "slope_lo", "slope_hi", "spearman", "n_users"):
        assert column in row.index
    assert row["slope_lo"] <= row["slope"] <= row["slope_hi"]


def test_signal_dependence_covers_every_model(tape, params, agreement):
    scored = pd.concat([
        reference_ranker_scores(tape, params, "pure_momentum"),
        reference_ranker_scores(tape, params, "oracle_reference"),
    ], ignore_index=True)
    result = signal_dependence(scored, agreement)
    assert set(result["model"]) == {"pure_momentum", "oracle_reference"}


def test_signal_dependence_needs_matching_keys(agreement):
    orphan = pd.DataFrame({"model": ["m"], "user_id": ["nobody"], "step": [1],
                           "perm_valid": [True], "uNDCG": [0.5]})
    with pytest.raises(ValueError, match="no overlapping"):
        signal_dependence(orphan, agreement)


def test_personalisation_curve_starts_undifferentiated(tape, trajectories, priors):
    """Before any behaviour is observed there is nothing individual to
    personalise with, so step 1 labels should be near-identical."""
    curve = personalisation_curve(tape, trajectories, priors)
    assert len(curve) == tape.n_steps
    first = curve[curve["step"] == 1].iloc[0]
    assert first["n_evidence"] == 0
    assert first["cross_user_tau"] > 0.85


def test_personalisation_emerges_once_behaviour_is_observed(tape, trajectories, priors):
    curve = personalisation_curve(tape, trajectories, priors)
    later = curve[curve["step"] >= 2]["cross_user_tau"]
    first = curve[curve["step"] == 1]["cross_user_tau"].iloc[0]
    assert later.mean() < first - 0.3


def test_personalisation_curve_reports_parameter_spread(tape, trajectories, priors):
    curve = personalisation_curve(tape, trajectories, priors)
    for column in ("step", "n_evidence", "cross_user_tau", "distinct_top1",
                   "lambda_spread", "gamma_spread"):
        assert column in curve.columns
    assert (curve["distinct_top1"] >= 1).all()


def test_a_partial_id_mismatch_fails_loudly(tape, params, agreement):
    """The dangerous case: controls join, real models vanish, table still
    looks fine. Harness output is keyed User_i, trajectories by name."""
    controls = reference_ranker_scores(tape, params, "pure_momentum")
    harness_style = controls.copy()
    harness_style["model"] = "gpt-5.2"
    harness_style["user_id"] = "User_0"          # different namespace

    with pytest.raises(ValueError, match="lost every row"):
        signal_dependence(pd.concat([controls, harness_style],
                                    ignore_index=True), agreement)


def test_matching_namespaces_keep_every_model(tape, params, agreement):
    a = reference_ranker_scores(tape, params, "pure_momentum")
    b = reference_ranker_scores(tape, params, "random")
    result = signal_dependence(pd.concat([a, b], ignore_index=True), agreement)
    assert set(result["model"]) == {"pure_momentum", "random"}
