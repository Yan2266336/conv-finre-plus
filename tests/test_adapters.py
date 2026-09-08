import os

import pytest

from conv_finre_plus.generation.adapters import (
    ONBOARDING_MARKER,
    from_legacy_user_conversation,
    from_multi_llm_finre_output,
)

from participants import real_name

LEGACY_DIR = "../user_conversation"
HISTORY = os.path.join(LEGACY_DIR, "User_0_conversation_history.json")
SELECT = os.path.join(LEGACY_DIR, "User_0_conversation_select.json")
MLLM = "outputs/uploaded_data_real_run/user_00/full_conversation.json"


@pytest.fixture(scope="module")
def conv():
    if not os.path.exists(HISTORY):
        pytest.skip("legacy user_conversation/ not available")
    return from_legacy_user_conversation(HISTORY, SELECT, user_id="User_0",
                                         user_name="User_0")


def test_marker_constant():
    assert ONBOARDING_MARKER.startswith("The onboarding is complete")


def test_conversation_has_23_steps(conv):
    assert len(conv.steps) == 23
    assert [s.step for s in conv.steps] == list(range(1, 24))


def test_onboarding_is_split_off_before_the_marker(conv):
    assert len(conv.onboarding) >= 2
    assert all(t["role"] in {"advisor", "user"} for t in conv.onboarding)
    assert all(ONBOARDING_MARKER not in t["content"] for t in conv.onboarding)


def test_choices_are_marked_as_human_ground_truth(conv):
    assert all(s.user_turn.choice_source == "human_ground_truth" for s in conv.steps)


def test_first_step_matches_the_published_labels(conv):
    step = conv.steps[0]
    assert step.user_turn.choice == "AMZN"
    assert step.advisor_panel.utility_advisor.rank[0] == "TSLA"
    assert step.advisor_panel.safety_advisor.rank[0] == "LIN"
    assert step.date == "2025-08-15"


def test_snapshot_numbers_survive_the_conversion(conv):
    amzn = conv.steps[0].market_snapshot["AMZN"]
    assert amzn.mu == pytest.approx(0.00646406, rel=1e-5)
    assert amzn.ret_7d == pytest.approx(0.039, abs=1e-3)
    assert amzn.current_price == pytest.approx(230.98, abs=0.01)
    assert len(amzn.price_trend) == 7


def test_source_is_human_and_arch_is_recorded(conv):
    assert conv.source.kind == "human"
    assert conv.generation.arch == "single_agent"
    assert conv.generation.mode == "realization"


def test_multi_llm_finre_output_converts():
    if not os.path.exists(MLLM):
        pytest.skip("multi_llm_finre output not available")
    conv = from_multi_llm_finre_output(MLLM)
    # a real file, so the name in it is the real one; resolved, not written
    assert conv.user_name == real_name("User_0")
    assert len(conv.steps) == 23
    assert conv.generation.arch == "multi_agent"
    assert len(conv.market.candidates) == 10
    assert all(s.user_turn.choice_source == "human_ground_truth" for s in conv.steps)
