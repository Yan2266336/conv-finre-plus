import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.references import build_reference_views

RAW = "data/market/multi_assets_20251017.json"


@pytest.fixture(scope="module")
def views():
    tape = build_tape_from_raw_json(RAW)
    return tape, build_reference_views(
        tape.snapshot(1), tape.tickers,
        lam_c=0.2282, gam_c=0.1330, lam_f=0.2282, gam_f=0.1330,
    )


def test_every_view_is_a_permutation_of_the_candidates(views):
    tape, v = views
    for rank in (v.utility_rank, v.revealed_rank, v.momentum_rank, v.safety_rank):
        assert sorted(rank) == sorted(tape.tickers)


def test_utility_rank_matches_published_labels(views):
    """Yan Wang step 1 in evaluation/conv_finre_eval_10users.jsonl."""
    _, v = views
    assert v.utility_rank == [
        "TSLA", "MRK", "AMZN", "VZ", "MMM", "SPG", "LIN", "XOM", "PG", "JPM"
    ]


def test_momentum_rank_matches_published_labels(views):
    _, v = views
    assert v.momentum_rank == [
        "TSLA", "MRK", "AMZN", "MMM", "SPG", "VZ", "LIN", "JPM", "XOM", "PG"
    ]


def test_safety_rank_matches_published_labels(views):
    _, v = views
    assert v.safety_rank == [
        "LIN", "VZ", "PG", "XOM", "AMZN", "MRK", "JPM", "SPG", "TSLA", "MMM"
    ]


def test_scores_are_consistent_with_ranks(views):
    _, v = views
    ordered = sorted(v.utility_scores_map, key=v.utility_scores_map.get, reverse=True)
    assert ordered == v.utility_rank


def test_u_best_and_u_worst_bracket_the_revealed_scores(views):
    _, v = views
    values = list(v.revealed_scores_map.values())
    assert v.u_best == pytest.approx(max(values))
    assert v.u_worst == pytest.approx(min(values))


def test_free_params_can_reorder_relative_to_constrained():
    tape = build_tape_from_raw_json(RAW)
    v = build_reference_views(
        tape.snapshot(1), tape.tickers,
        lam_c=0.23, gam_c=0.13, lam_f=1.05, gam_f=-2.30,
    )
    assert v.revealed_rank != v.utility_rank
