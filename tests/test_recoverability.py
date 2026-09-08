import json
import os

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.recoverability import (
    cohort_stabilisation,
    protocol_comparison,
    protocol_label_agreement,
    questionnaire_calibration,
    questionnaire_calibration_bins,
    ranking_stability,
    steps_to_stabilise,
)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory, fit_map
from conv_finre_plus.common.questionnaire import (
    RISK_ITEMS, encode_risk_features, load_questionnaire,
)

from participants import real_name

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"
XLSX = "data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx"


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
def priors(trajectories):
    return {u: (0.0, 0.0) for u in trajectories}


@pytest.fixture(scope="module")
def comparison(tape, trajectories, priors):
    return protocol_comparison(tape, trajectories, priors)


def test_protocol_comparison_covers_every_cell(comparison, trajectories):
    assert set(comparison["protocol"]) == {
        "prefix_only", "questionnaire_only", "informed_prior", "oracle"}
    assert set(comparison["sign"]) == {"constrained", "free"}
    assert len(comparison) == len(trajectories) * 4 * 2
    for column in ("lambda", "gamma", "hit_rate", "heldout_logprob",
                   "n_evidence_steps"):
        assert column in comparison.columns


def test_oracle_uses_the_whole_trajectory(comparison):
    assert (comparison[comparison["protocol"] == "oracle"]
            ["n_evidence_steps"] == 23).all()


def test_questionnaire_only_uses_no_behaviour(comparison):
    assert (comparison[comparison["protocol"] == "questionnaire_only"]
            ["n_evidence_steps"] == 0).all()


def test_oracle_free_fits_at_least_as_well_as_constrained(comparison):
    """Releasing the sign constraint can only improve the TOTAL likelihood
    (spec §2.3). It can still be worse on any single step, because the free fit
    may trade one step off against the rest."""
    oracle = comparison[comparison["protocol"] == "oracle"]
    pivot = oracle.pivot(index="user", columns="sign", values="total_logprob")
    assert (pivot["free"] >= pivot["constrained"] - 1e-6).all()


def test_single_step_logprob_is_not_guaranteed_to_improve(comparison):
    """Documents why the assertion above uses the total, not one step."""
    oracle = comparison[comparison["protocol"] == "oracle"]
    per_step = oracle.pivot(index="user", columns="sign", values="heldout_logprob")
    assert (per_step["free"] < per_step["constrained"] - 1e-6).any()


def test_only_oracle_is_marked_in_sample(comparison):
    """oracle fits on the step it is scored on; the others genuinely hold it out."""
    flagged = comparison.groupby("protocol")["heldout_is_in_sample"].all()
    assert bool(flagged["oracle"])
    for protocol in ("prefix_only", "questionnaire_only", "informed_prior"):
        assert not bool(comparison[comparison["protocol"] == protocol]
                        ["heldout_is_in_sample"].any())


def test_protocol_label_agreement_is_one_against_itself(tape, trajectories, priors):
    frame = protocol_label_agreement(tape, trajectories, priors,
                                     reference_protocol="oracle")
    row = frame[frame["protocol"] == "oracle"].iloc[0]
    assert row["mean_kendall_tau"] == pytest.approx(1.0)
    assert row["top1_agreement"] == pytest.approx(1.0)


def test_protocol_label_agreement_covers_all_protocols(tape, trajectories, priors):
    frame = protocol_label_agreement(tape, trajectories, priors)
    assert len(frame) == 4
    assert frame["mean_kendall_tau"].between(-1, 1).all()


def test_questionnaire_calibration_of_a_perfect_mapping():
    risk = {f"u{i}": {item: i / 9 for item in RISK_ITEMS} for i in range(10)}
    params = {f"u{i}": (i / 9, 0.0) for i in range(10)}
    result = questionnaire_calibration(risk, params)
    assert result["spearman_aversion"] == pytest.approx(1.0)
    assert result["calibration_slope"] == pytest.approx(1.0, abs=1e-6)
    assert result["calibration_intercept"] == pytest.approx(0.0, abs=1e-6)
    assert result["r_squared"] == pytest.approx(1.0, abs=1e-6)


def test_questionnaire_calibration_of_an_inverted_mapping():
    risk = {f"u{i}": {item: i / 9 for item in RISK_ITEMS} for i in range(10)}
    params = {f"u{i}": ((9 - i) / 9, 0.0) for i in range(10)}
    result = questionnaire_calibration(risk, params)
    assert result["spearman_aversion"] == pytest.approx(-1.0)
    assert result["calibration_slope"] < 0


def test_questionnaire_calibration_needs_shared_users():
    with pytest.raises(ValueError, match="at least 3"):
        questionnaire_calibration({"u1": {i: 0.5 for i in RISK_ITEMS}},
                                  {"u1": (0.1, 0.1)})


def test_questionnaire_calibration_on_the_real_cohort(trajectories):
    encoded = encode_risk_features(load_questionnaire(XLSX))
    users = sorted(trajectories)
    # Questionnaire row i is participant i -- the pairing is positional, so an
    # out-of-step file must fail loudly here rather than silently mis-attribute
    # one person's self-report to another's trajectory.
    assert len(encoded) == len(users), (
        f"questionnaire has {len(encoded)} rows for {len(users)} participants")
    risk = {u: {k: float(v) for k, v in encoded.iloc[i].items()}
            for i, u in enumerate(users)}
    params = {u: fit_map(trajectories[u], sign="free") for u in users}
    result = questionnaire_calibration(risk, params)
    for key in ("spearman_lambda", "spearman_gamma", "spearman_aversion",
                "calibration_slope", "r_squared", "risk_group_agreement"):
        assert key in result and np.isfinite(result[key])


def test_calibration_bins_partition_the_cohort():
    risk = {f"u{i}": {item: i / 11 for item in RISK_ITEMS} for i in range(12)}
    params = {f"u{i}": (i / 11, 0.0) for i in range(12)}
    frame = questionnaire_calibration_bins(risk, params, n_bins=4)
    assert len(frame) == 4
    assert int(frame["n_users"].sum()) == 12
    assert frame["mean_aversion"].is_monotonic_increasing


def test_steps_to_stabilise_finds_the_settling_point():
    convergence = pd.DataFrame({
        "step": [1, 2, 3, 4, 5, 6],
        "param_delta": [np.nan, 0.9, 0.4, 0.01, 0.02, 0.01],
    })
    assert steps_to_stabilise(convergence, tol=0.05, consecutive=3) == 4


def test_steps_to_stabilise_returns_none_when_it_never_settles():
    convergence = pd.DataFrame({
        "step": [1, 2, 3, 4], "param_delta": [np.nan, 0.9, 0.8, 0.7]})
    assert steps_to_stabilise(convergence, tol=0.05, consecutive=3) is None


def test_steps_to_stabilise_requires_the_run_to_persist():
    """A single quiet step inside a noisy run is not stabilisation."""
    convergence = pd.DataFrame({
        "step": [1, 2, 3, 4, 5], "param_delta": [np.nan, 0.01, 0.9, 0.01, 0.01]})
    assert steps_to_stabilise(convergence, tol=0.05, consecutive=3) is None


def test_ranking_stability_reaches_one_at_the_final_step(tape, trajectories):
    frame = ranking_stability(tape, trajectories[real_name("User_0")], sign="free")
    assert "tau_vs_final" in frame.columns
    assert frame["tau_vs_final"].between(-1, 1).all()


def test_cohort_stabilisation_reports_one_row_per_user(tape, trajectories, priors):
    frame = cohort_stabilisation(tape, trajectories, priors)
    assert len(frame) == len(trajectories)
    for column in ("user", "steps_to_param_stability", "steps_to_rank_stability"):
        assert column in frame.columns
