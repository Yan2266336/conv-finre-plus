import json
import os

import pytest

from conv_finre_plus.analysis.loaders import (
    latest_sample_file,
    load_results_tree,
    load_samples,
    parse_final_rank,
    to_frame,
)

CANDS = ["AMZN", "JPM", "LIN", "MMM", "MRK", "PG", "SPG", "TSLA", "VZ", "XOM"]
REAL_ROOT = os.path.join(os.environ.get("CFP_HARNESS_ROOT", ""), "conv_finre")

needs_real = pytest.mark.skipif(
    not os.path.isdir(REAL_ROOT), reason="harness results not available")


def test_parse_plain_json():
    text = '{"final_rank": ' + json.dumps(CANDS) + '}'
    assert parse_final_rank(text, CANDS) == CANDS


def test_parse_strips_markdown_fences():
    text = "```json\n" + '{"final_rank": ' + json.dumps(CANDS) + "}\n```"
    assert parse_final_rank(text, CANDS) == CANDS


def test_parse_tolerates_surrounding_prose():
    text = 'Here is the answer:\n{"final_rank": ' + json.dumps(CANDS) + '}\nHope this helps.'
    assert parse_final_rank(text, CANDS) == CANDS


def test_parse_rejects_a_non_permutation():
    assert parse_final_rank('{"final_rank": ' + json.dumps(CANDS[:5]) + '}', CANDS) is None


def test_parse_rejects_duplicates():
    assert parse_final_rank('{"final_rank": ' + json.dumps([CANDS[0]] * 10) + '}',
                            CANDS) is None


def test_parse_rejects_unparseable_text():
    assert parse_final_rank("Here is the JSON requested:", CANDS) is None


def test_parse_rejects_empty():
    assert parse_final_rank("", CANDS) is None


@needs_real
def test_load_real_gpt5_samples():
    path = latest_sample_file(os.path.join(REAL_ROOT, "gpt-5.2"))
    rows = load_samples(path, model="gpt-5.2", condition_name="full")
    assert len(rows) == 230
    row = rows[0]
    assert row.model == "gpt-5.2"
    assert row.user_id == "User_0"
    assert row.step == 1
    assert row.perm_valid is True
    assert sorted(row.final_rank) == sorted(row.labels["utility_rank"])
    assert "uNDCG" in row.harness_metrics


@needs_real
def test_degenerate_model_is_marked_invalid():
    """gpt2 emits prose, not JSON: it must load with perm_valid False, not crash."""
    path = latest_sample_file(os.path.join(REAL_ROOT, "gpt2"))
    rows = load_samples(path, model="gpt2", condition_name="full")
    assert len(rows) == 230
    assert all(not r.perm_valid for r in rows)
    assert all(r.final_rank is None for r in rows)


@needs_real
def test_load_results_tree_covers_every_model():
    frame = load_results_tree(REAL_ROOT, condition_name="full")
    assert frame["model"].nunique() >= 7
    assert len(frame) == frame["model"].nunique() * 230
    for column in ("model", "user_id", "step", "final_rank", "perm_valid", "labels"):
        assert column in frame.columns


@needs_real
def test_model_subset_is_respected():
    frame = load_results_tree(REAL_ROOT, condition_name="full",
                              models=["gpt-5.2", "gpt-4o"])
    assert set(frame["model"]) == {"gpt-5.2", "gpt-4o"}


def test_to_frame_of_an_empty_list_has_the_right_columns():
    frame = to_frame([])
    assert list(frame.columns) == [
        "model", "condition_name", "record_id", "user_id", "step",
        "final_rank", "json_valid", "perm_valid", "labels", "condition",
        "harness_metrics",
    ]


TEN = ["AMZN", "JPM", "LIN", "MMM", "MRK", "PG", "SPG", "TSLA", "VZ", "XOM"]
RANKED = ["LIN", "PG", "VZ", "JPM", "MRK", "SPG", "XOM", "MMM", "AMZN", "TSLA"]


def test_a_ranking_under_another_key_is_still_a_ranking():
    """gemma-3 answered with `ranked_stocks` and a correct permutation. Reading
    only `final_rank` threw away 966 usable answers and scored the model zero."""
    from conv_finre_plus.analysis.loaders import parse_final_rank

    text = ('upper bound:\n```json\n{"user_risk_preference": "Conservative",\n'
            ' "rationale": "...", "ranked_stocks": %s}\n```' % json.dumps(RANKED))
    assert parse_final_rank(text, TEN) == RANKED


def test_a_key_that_does_not_name_a_ranking_is_not_read_as_one():
    """The prompt lists the candidates; a model echoing them back has not
    answered, and reading any list at all would score that echo."""
    from conv_finre_plus.analysis.loaders import parse_final_rank

    text = json.dumps({"candidates": TEN, "note": "I cannot rank these"})
    assert parse_final_rank(text, TEN) is None


def test_the_strict_key_still_wins_when_both_are_present():
    from conv_finre_plus.analysis.loaders import parse_final_rank

    text = json.dumps({"ranked_stocks": TEN, "final_rank": RANKED})
    assert parse_final_rank(text, TEN) == RANKED


def test_a_partial_list_is_refused_however_it_is_labelled():
    from conv_finre_plus.analysis.loaders import parse_final_rank

    assert parse_final_rank(json.dumps({"ranking": RANKED[:5]}), TEN) is None
    assert parse_final_rank(json.dumps({"ranking": RANKED + ["AMZN"]}), TEN) is None


def test_prose_around_a_ranking_object_is_tolerated():
    from conv_finre_plus.analysis.loaders import parse_final_rank

    text = f"Here is my answer.\n{json.dumps({'order': RANKED})}\nHope that helps."
    assert parse_final_rank(text, TEN) == RANKED
