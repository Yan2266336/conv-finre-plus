import pytest

from conv_finre_plus.analysis.metrics_rec import (
    GAIN_FUNCTIONS,
    hit_at_k,
    kendall_tau_vs,
    ndcg,
    normalized_utility_regret,
    pairwise_utility_accuracy,
    reciprocal_rank,
    score_row,
    topk_expected_utility,
    undcg,
)

REF = ["A", "B", "C", "D"]
SCORES = {"A": 1.0, "B": 0.5, "C": -0.2, "D": -1.0}


def test_gain_functions_available():
    assert set(GAIN_FUNCTIONS) == {"legacy_linear", "exp_k3", "exp_k6", "score_minmax"}


def test_perfect_ranking_scores_one():
    for name in GAIN_FUNCTIONS:
        assert undcg(REF, REF, gain=name, scores=SCORES) == pytest.approx(1.0)


def test_reversed_ranking_scores_below_one():
    assert undcg(list(reversed(REF)), REF, gain="exp_k3") < 1.0


def test_exponential_gain_is_more_discriminative_than_legacy():
    """The whole point of switching gain functions (spec §5.3)."""
    reversed_rank = list(reversed(REF))
    assert undcg(reversed_rank, REF, gain="exp_k3") < \
           undcg(reversed_rank, REF, gain="legacy_linear")


def test_legacy_gain_reproduces_the_harness_formula():
    """gain = n - i with log2 discount, verified against real harness output."""
    n = len(REF)
    gains = {t: n - i for i, t in enumerate(REF)}
    pred = ["C", "A", "D", "B"]
    assert undcg(pred, REF, gain="legacy_linear") == pytest.approx(ndcg(pred, gains))


def test_score_minmax_uses_the_supplied_scores():
    assert 0.0 < undcg(["B", "A", "C", "D"], REF, gain="score_minmax",
                       scores=SCORES) < 1.0


def test_score_minmax_requires_scores():
    with pytest.raises(ValueError, match="scores"):
        undcg(REF, REF, gain="score_minmax")


def test_unknown_gain_raises():
    with pytest.raises(ValueError, match="unknown gain"):
        undcg(REF, REF, gain="magic")


def test_ndcg_of_uniform_gains_is_one():
    assert ndcg(["B", "A"], {"A": 1.0, "B": 1.0}) == pytest.approx(1.0)


def test_reciprocal_rank():
    assert reciprocal_rank(["A", "B", "C"], "A") == pytest.approx(1.0)
    assert reciprocal_rank(["A", "B", "C"], "C") == pytest.approx(1 / 3)
    assert reciprocal_rank(["A", "B"], "Z") == 0.0


def test_hit_at_k():
    assert hit_at_k(["A", "B", "C"], "B", 1) == 0.0
    assert hit_at_k(["A", "B", "C"], "B", 3) == 1.0
    assert hit_at_k(["A", "B", "C"], "Z", 3) == 0.0


def test_kendall_tau_of_identical_rankings_is_one():
    assert kendall_tau_vs(REF, REF) == pytest.approx(1.0)


def test_kendall_tau_of_reversed_rankings_is_minus_one():
    assert kendall_tau_vs(list(reversed(REF)), REF) == pytest.approx(-1.0)


def test_kendall_tau_of_an_unknown_ticker_is_zero():
    assert kendall_tau_vs(["Z"], REF) == 0.0


def test_normalized_utility_regret_is_zero_for_the_best_pick():
    assert normalized_utility_regret(REF, SCORES, 1.0, -1.0) == pytest.approx(0.0)


def test_normalized_utility_regret_is_one_for_the_worst_pick():
    assert normalized_utility_regret(["D", "A", "B", "C"], SCORES, 1.0, -1.0) == \
           pytest.approx(1.0)


def test_normalized_utility_regret_is_bounded():
    for pred in (REF, list(reversed(REF)), ["B", "D", "A", "C"]):
        assert 0.0 <= normalized_utility_regret(pred, SCORES, 1.0, -1.0) <= 1.0


def test_pairwise_utility_accuracy_of_a_perfect_ranking_is_one():
    assert pairwise_utility_accuracy(REF, SCORES) == pytest.approx(1.0)


def test_pairwise_utility_accuracy_of_a_reversed_ranking_is_zero():
    assert pairwise_utility_accuracy(list(reversed(REF)), SCORES) == pytest.approx(0.0)


def test_topk_expected_utility_averages_the_top_k():
    assert topk_expected_utility(REF, SCORES, 1) == pytest.approx(1.0)
    assert topk_expected_utility(REF, SCORES, 2) == pytest.approx(0.75)


def test_score_row_produces_every_metric():
    row = {
        "final_rank": REF, "perm_valid": True,
        "labels": {
            "revealed_rank": REF, "utility_rank": REF,
            "momentum_rank": ["B", "A", "C", "D"], "safety_rank": ["D", "C", "B", "A"],
            "user_choice": "B", "revealed_scores": SCORES, "utility_scores": SCORES,
            "u_best": 1.0, "u_worst": -1.0,
        },
    }
    scored = score_row(row)
    for key in ("uNDCG", "MRR", "HR@1", "HR@3", "EAS_utility", "EAS_momentum",
                "EAS_safety", "NUR", "PUA", "TopK_EU@1", "TopK_EU@3"):
        assert key in scored, key
    assert scored["uNDCG"] == pytest.approx(1.0)
    assert scored["MRR"] == pytest.approx(0.5)


def test_score_row_of_an_invalid_response_is_all_zero_but_worst_regret():
    row = {"final_rank": None, "perm_valid": False,
           "labels": {"revealed_rank": REF, "user_choice": "A",
                      "revealed_scores": SCORES, "u_best": 1.0, "u_worst": -1.0}}
    scored = score_row(row)
    assert scored["uNDCG"] == 0.0
    assert scored["NUR"] == 1.0


def test_choice_dependent_metrics_are_withheld_without_a_human_choice():
    """A market-replay window has no human in it; MRR/HR are undefined there,
    and a perfect ranking must not be reported as scoring 0 on them."""
    from conv_finre_plus.analysis.metrics_rec import (
        CHOICE_DEPENDENT_METRICS, available_metrics,
    )

    replay = {"revealed_rank": REF, "revealed_scores": SCORES,
              "u_best": 1.0, "u_worst": -1.0, "user_choice": ""}
    usable = available_metrics(replay)
    for metric in CHOICE_DEPENDENT_METRICS:
        assert metric not in usable
    assert "uNDCG" in usable and "NUR" in usable


def test_all_metrics_available_when_both_choice_and_scores_are_present():
    from conv_finre_plus.analysis.metrics_rec import available_metrics

    complete = {"revealed_rank": REF, "revealed_scores": SCORES,
                "u_best": 1.0, "u_worst": -1.0, "user_choice": "A"}
    assert set(available_metrics(complete)) == set(
        ["uNDCG", "MRR", "HR@1", "HR@3", "EAS_utility", "EAS_momentum",
         "EAS_safety", "NUR", "PUA", "TopK_EU@1", "TopK_EU@3"])
