import json
import os

import pytest

from conv_finre_plus.datasets.render import (
    ONBOARDING_MARKER,
    format_market_snapshot,
    marker_message,
    messages_to_prompt_text,
    render_panel_message,
    render_step_pair,
)
from conv_finre_plus.generation.adapters import from_legacy_user_conversation

LEGACY_DIR = "../user_conversation"
HISTORY = os.path.join(LEGACY_DIR, "User_0_conversation_history.json")
SELECT = os.path.join(LEGACY_DIR, "User_0_conversation_select.json")
EVAL = "../evaluation/conv_finre_eval_10users.jsonl"


@pytest.fixture(scope="module")
def conv():
    if not os.path.exists(HISTORY):
        pytest.skip("legacy user_conversation/ not available")
    return from_legacy_user_conversation(HISTORY, SELECT, "User_0", "Yan Wang")


@pytest.fixture(scope="module")
def legacy_history():
    if not os.path.exists(HISTORY):
        pytest.skip("legacy user_conversation/ not available")
    with open(HISTORY, encoding="utf-8") as f:
        return json.load(f)


def test_marker_constant_and_message():
    assert ONBOARDING_MARKER.startswith("The onboarding is complete")
    assert marker_message() == {"role": "system", "content": ONBOARDING_MARKER}


def test_panel_message_matches_the_legacy_rendering(conv, legacy_history):
    """Step 1's advisor message must reproduce the published history verbatim."""
    assert render_panel_message(conv.steps[0]) == legacy_history[9]["content"]


def test_panel_message_has_the_expected_shape(conv):
    text = render_panel_message(conv.steps[0])
    assert text.startswith("Panel Discussion - Advisor1: ")
    assert " Advisor2: " in text
    assert " Advisor3: " in text


def test_step_pair_is_advisor_then_user(conv):
    pair = render_step_pair(conv.steps[0])
    assert [m["role"] for m in pair] == ["advisor", "user"]
    assert pair[1]["content"] == conv.steps[0].user_turn.msg


def test_market_snapshot_matches_the_published_prompt(conv):
    """The snapshot block must be byte-identical to the released eval file."""
    if not os.path.exists(EVAL):
        pytest.skip("evaluation jsonl not available")
    with open(EVAL, encoding="utf-8") as f:
        record = next(json.loads(line) for line in f
                      if json.loads(line)["id"] == "User_0_step_1")

    tickers = record["meta"]["candidate_tickers"]
    rendered = format_market_snapshot(conv.steps[0].market_snapshot, tickers)
    for line in rendered.splitlines():
        assert line in record["prompt"], line


def test_market_snapshot_lists_every_ticker_in_order(conv):
    tickers = sorted(conv.steps[0].market_snapshot)
    lines = format_market_snapshot(conv.steps[0].market_snapshot, tickers).splitlines()
    assert [ln.split(":")[0] for ln in lines] == tickers


def test_prompt_text_labels_each_role():
    text = messages_to_prompt_text([
        {"role": "advisor", "content": "hello"},
        {"role": "user", "content": "hi"},
    ])
    assert "[ADVISOR]" in text and "[USER]" in text
    assert text.index("[ADVISOR]") < text.index("[USER]")
