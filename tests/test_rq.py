import json
import os

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.loaders import load_results_tree
from conv_finre_plus.analysis.metrics_rec import score_frame
from conv_finre_plus.analysis.rq import (
    robustness_across_conditions,
    rq1_preference_recoverability,
    rq4_recommender_capability,
    rq5_history_ablation,
    rq6_synthetic_augmentation,
)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"
HARNESS = "/gpfs/radev/home/yw937/inference/FinBen/results"

needs_harness = pytest.mark.skipif(
    not os.path.isdir(HARNESS), reason="harness results not available")


@pytest.fixture(scope="module")
def trajectories():
    tape = build_tape_from_raw_json(RAW)
    out = {}
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if fn.startswith("run_summary_"):
            name = fn.rsplit(" - ", 1)[-1].removesuffix(".json")
            with open(os.path.join(TRAJ_DIR, fn), encoding="utf-8") as f:
                out[name] = build_trajectory(
                    tape, json.load(f)["selections"], tape.tickers)
    return tape, out


def test_rq1_produces_every_table(trajectories):
    tape, trajs = trajectories
    result = rq1_preference_recoverability(tape, trajs)
    for key in ("cohort_constrained", "cohort_free", "separation",
                "discriminativeness", "convergence"):
        assert key in result, key
    # The count scales with the cohort (5 of 10, 14 of 42); the contrast is
    # what RQ1 claims, so that is what is pinned.
    n = len(result["cohort_constrained"])
    assert 0 < int(result["cohort_constrained"]["degenerate"].sum()) < n
    assert int(result["cohort_free"]["degenerate"].sum()) == 0


def test_rq1_separation_table_compares_both_signs(trajectories):
    tape, trajs = trajectories
    separation = rq1_preference_recoverability(tape, trajs)["separation"]
    assert set(separation["sign"]) == {"constrained", "free"}
    assert float(separation[separation["sign"] == "free"]
                 ["diagonal_best_rate"].iloc[0]) == pytest.approx(1.0)


@needs_harness
def test_rq4_on_real_harness_output():
    frame = load_results_tree(os.path.join(HARNESS, "conv_finre"), "full")
    result = rq4_recommender_capability({"full": frame}, reference="utility")
    assert "summary" in result and "pairwise" in result
    assert len(result["summary"]) >= 7
    assert result["summary"]["uNDCG_mean"].between(0, 1).all()


@needs_harness
def test_rq4_gain_choice_changes_the_spread():
    """The exponential gain must separate the *working* models more than the
    legacy one.

    A model that never emits valid JSON scores a flat 0, and that single
    outlier dominates any aggregate spread statistic -- it measures distance
    to the degenerate model, not discrimination among real ones. So compare
    only models that actually produced rankings.
    """
    frame = load_results_tree(os.path.join(HARNESS, "conv_finre"), "full")
    working = frame.groupby("model")["perm_valid"].mean()
    keep = set(working[working > 0.5].index)
    subset = frame[frame["model"].isin(keep)]
    assert len(keep) >= 5

    def spread(gain):
        means = score_frame(subset, gain=gain, reference="utility") \
            .groupby("model")["uNDCG"].mean()
        return float(means.max() - means.min())

    assert spread("exp_k3") > spread("legacy_linear")
    assert spread("exp_k6") > spread("exp_k3")


@needs_harness
def test_a_format_failing_model_scores_zero_not_missing():
    """gpt2 emits prose; it must land at 0, never be quietly dropped."""
    frame = load_results_tree(os.path.join(HARNESS, "conv_finre"), "full")
    summary = rq4_recommender_capability({"full": frame},
                                         reference="utility")["summary"]
    row = summary[summary["model"] == "gpt2"]
    assert len(row) == 1
    assert float(row["uNDCG_mean"].iloc[0]) == pytest.approx(0.0)
    assert float(row["MRR_mean"].iloc[0]) == pytest.approx(0.0)
    assert float(row["valid_rate"].iloc[0]) == pytest.approx(0.0)
    # NUR would also be at its worst value, but these labels cannot support it.


def test_invalid_response_takes_the_worst_regret_when_scores_exist():
    """With per-ticker scores available, a format failure must score worst
    regret, not a flattering zero."""
    from conv_finre_plus.analysis.metrics_rec import score_row

    scored = score_row({
        "final_rank": None, "perm_valid": False,
        "labels": {"revealed_rank": ["A", "B"],
                   "revealed_scores": {"A": 1.0, "B": 0.0},
                   "user_choice": "A", "u_best": 1.0, "u_worst": 0.0},
    })
    assert scored["uNDCG"] == 0.0
    assert scored["NUR"] == 1.0


@needs_harness
def test_rq5_compares_history_conditions():
    frames = {
        "full": load_results_tree(os.path.join(HARNESS, "conv_finre"), "full"),
        "onboarding_only": load_results_tree(
            os.path.join(HARNESS, "conv_finre_nohis"), "onboarding_only"),
    }
    table = rq5_history_ablation(frames, reference="utility")
    assert set(table["condition_name"]) == {"full", "onboarding_only"}
    for column in ("model", "condition_name", "mean", "lo", "hi"):
        assert column in table.columns


def _variant_frame(order_by_model):
    """Each model gets a distinct ranking quality, so the variants have a real
    ordering to agree or disagree about."""
    reference = ["A", "B", "C"]
    rows = []
    for model, pred in order_by_model.items():
        for user in range(5):
            rows.append({
                "model": model, "user_id": f"u{user}", "step": 1,
                "perm_valid": True, "final_rank": list(pred),
                "labels": {"utility_rank": reference, "revealed_rank": reference,
                           "momentum_rank": reference, "safety_rank": reference,
                           "user_choice": "A",
                           "utility_scores": {"A": 1.0, "B": 0.5, "C": 0.0},
                           "revealed_scores": {"A": 1.0, "B": 0.5, "C": 0.0},
                           "u_best": 1.0, "u_worst": 0.0},
            })
    return pd.DataFrame(rows)


def test_robustness_across_conditions_agrees_when_orderings_match():
    ordering = {"m1": ["A", "B", "C"], "m2": ["B", "A", "C"], "m3": ["C", "B", "A"]}
    table = robustness_across_conditions(
        {"primary": _variant_frame(ordering), "vol": _variant_frame(ordering)},
        "primary")
    assert list(table["variant"]) == ["vol"]
    assert float(table["kendall_tau"].iloc[0]) == pytest.approx(1.0)
    assert float(table["pairwise_winner_agreement"].iloc[0]) == pytest.approx(1.0)


def test_robustness_across_conditions_detects_a_reordering():
    primary = {"m1": ["A", "B", "C"], "m2": ["B", "A", "C"], "m3": ["C", "B", "A"]}
    flipped = {"m1": ["C", "B", "A"], "m2": ["B", "A", "C"], "m3": ["A", "B", "C"]}
    table = robustness_across_conditions(
        {"primary": _variant_frame(primary), "vol": _variant_frame(flipped)},
        "primary")
    assert float(table["kendall_tau"].iloc[0]) < 0.0


def test_robustness_rejects_a_missing_baseline():
    with pytest.raises(ValueError, match="baseline variant"):
        robustness_across_conditions({"vol": pd.DataFrame()}, "primary")


def test_rq6_returns_a_gain_curve():
    def frame_for(seed):
        r = np.random.default_rng(seed)
        rows = []
        for user in range(20):
            for model, value in (("m1", 0.9), ("m2", 0.6), ("m3", 0.3)):
                rows.append({"model": model, "user_id": f"u{user}", "step": 1,
                             "perm_valid": True, "uNDCG": value + r.normal(0, 0.1)})
        return pd.DataFrame(rows)

    table = rq6_synthetic_augmentation(frame_for(1), frame_for(2),
                                       h_values=[5, 10], n_synth=10)
    assert list(table["h"]) == [5, 10]
    assert "mean_gain" in table.columns


@needs_harness
def test_rq4_refuses_to_pool_conditions():
    """Pooling with-history and without-history would fold RQ5 into RQ4."""
    frames = {
        "full": load_results_tree(os.path.join(HARNESS, "conv_finre"), "full"),
        "onboarding_only": load_results_tree(
            os.path.join(HARNESS, "conv_finre_nohis"), "onboarding_only"),
    }
    with pytest.raises(ValueError, match="rq4 needs one condition"):
        rq4_recommender_capability(frames, reference="utility")

    picked = rq4_recommender_capability(frames, reference="utility",
                                        condition="full")
    assert picked["condition"] == "full"
    assert len(picked["scored"]) == len(frames["full"])


@needs_harness
def test_rq4_rejects_an_unknown_condition():
    frame = load_results_tree(os.path.join(HARNESS, "conv_finre"), "full")
    with pytest.raises(ValueError, match="not among"):
        rq4_recommender_capability({"full": frame}, reference="utility",
                                   condition="nope")


@needs_harness
def test_score_dependent_metrics_are_withheld_when_labels_lack_scores():
    """The published labels carry rankings but no per-ticker scores; NUR and
    friends must be reported as unavailable, not as a constant zero."""
    from conv_finre_plus.analysis.metrics_rec import SCORE_DEPENDENT_METRICS

    frame = load_results_tree(os.path.join(HARNESS, "conv_finre"), "full")
    result = rq4_recommender_capability({"full": frame}, reference="utility")
    for metric in SCORE_DEPENDENT_METRICS:
        assert metric not in result["available_metrics"]
        assert f"{metric}_mean" not in result["summary"].columns
    assert "uNDCG" in result["available_metrics"]


def test_available_metrics_returns_everything_when_scores_are_present():
    from conv_finre_plus.analysis.metrics_rec import (
        SCORE_DEPENDENT_METRICS, available_metrics,
    )

    with_scores = {"revealed_rank": ["A", "B"], "revealed_scores": {"A": 1.0, "B": 0.0}}
    assert set(SCORE_DEPENDENT_METRICS) <= set(available_metrics(with_scores))
    without = {"utility_rank": ["A", "B"]}
    assert not set(SCORE_DEPENDENT_METRICS) & set(available_metrics(without))


@needs_harness
def test_rq4_rejects_a_metric_the_labels_cannot_support():
    frame = load_results_tree(os.path.join(HARNESS, "conv_finre"), "full")
    with pytest.raises(ValueError, match="not supported by these labels"):
        rq4_recommender_capability({"full": frame}, reference="utility",
                                   metric="NUR")


def test_rq1_includes_the_section_5_5_tables(trajectories):
    tape, trajs = trajectories
    result = rq1_preference_recoverability(tape, trajs)
    for key in ("protocol_comparison", "protocol_label_agreement", "stabilisation"):
        assert key in result, key
    assert set(result["protocol_comparison"]["protocol"]) == {
        "prefix_only", "questionnaire_only", "informed_prior", "oracle"}


def test_rq1_calibration_appears_when_risk_scores_are_supplied(trajectories):
    from conv_finre_plus.common.questionnaire import (
        encode_risk_features, load_questionnaire,
    )

    tape, trajs = trajectories
    encoded = encode_risk_features(load_questionnaire(
        "data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx"))
    users = sorted(trajs)
    assert len(encoded) == len(users), (
        f"questionnaire has {len(encoded)} rows for {len(users)} participants")
    risk = {u: {k: float(v) for k, v in encoded.iloc[i].items()}
            for i, u in enumerate(users)}

    result = rq1_preference_recoverability(tape, trajs, risk_scores=risk)
    assert "questionnaire_calibration" in result
    assert "calibration_bins" in result
    assert len(result["questionnaire_calibration"]) == 1
    assert "spearman_aversion" in result["questionnaire_calibration"].columns


def test_rq1_omits_calibration_without_risk_scores(trajectories):
    tape, trajs = trajectories
    result = rq1_preference_recoverability(tape, trajs)
    assert "questionnaire_calibration" not in result
