import json
import pytest

from conv_finre_plus.generation.evidence import EvidenceBundle
from conv_finre_plus.generation.roles import (
    FORBIDDEN_TERMS,
    GENERATIVE_ROLES,
    ONBOARDING_SYSTEM,
    ROLE_NAMES,
    extract_ticker,
    parse_advisor_panel,
    parse_coordinator,
    parse_critique,
    parse_onboarding,
    parse_user_turn,
    render_user_prompt,
    strip_fences,
    system_prompt,
)

CANDS = ["AMZN", "JPM", "LIN", "MMM", "MRK", "PG", "SPG", "TSLA", "VZ", "XOM"]


def test_role_names():
    assert ROLE_NAMES == (
        "profile_interpreter", "market_narrator", "advisors",
        "user_realizer", "consistency_critic", "coordinator",
    )


def test_every_role_has_a_system_prompt():
    for role in ROLE_NAMES:
        assert len(system_prompt(role)) > 50


def test_unknown_role_raises():
    with pytest.raises(ValueError, match="unknown role"):
        system_prompt("nope")


def test_generative_roles_are_told_not_to_leak():
    for role in GENERATIVE_ROLES:
        prompt = system_prompt(role).lower()
        for term in FORBIDDEN_TERMS:
            assert term in prompt, f"{role} prompt omits forbidden term {term!r}"


def test_critic_is_given_the_same_forbidden_term_list():
    """The critic can only detect a leak if it knows what to look for."""
    prompt = system_prompt("consistency_critic").lower()
    for term in FORBIDDEN_TERMS:
        assert term in prompt, f"critic prompt omits forbidden term {term!r}"


def test_generative_roles_are_a_subset_of_all_roles():
    assert set(GENERATIVE_ROLES) < set(ROLE_NAMES)


def test_onboarding_system_is_distinctive():
    """Backends must be able to tell onboarding apart from a normal step."""
    assert "onboarding interview" in ONBOARDING_SYSTEM.lower()
    for role in ROLE_NAMES:
        assert "onboarding interview" not in system_prompt(role).lower()


def test_strip_fences_removes_markdown():
    assert strip_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_fences("plain") == "plain"


def test_extract_ticker_picks_a_candidate():
    assert extract_ticker("I will go with (MRK) this week.", CANDS) == "MRK"
    assert extract_ticker("no ticker here", CANDS) is None


def test_extract_ticker_ignores_non_candidates():
    assert extract_ticker("I like NVDA", CANDS) is None


def test_parse_advisor_panel_reads_three_labelled_sections():
    text = (
        "utility: TSLA balances growth and control (TSLA).\n"
        "momentum: TSLA has the strongest run (TSLA).\n"
        "risk: LIN is the calmest name here (LIN).\n"
    )
    panel = parse_advisor_panel(text, CANDS)
    assert set(panel) == {"utility_advisor", "momentum_advisor", "safety_advisor"}
    assert "TSLA" in panel["utility_advisor"]["msg"]
    assert "LIN" in panel["safety_advisor"]["msg"]


def test_parse_advisor_panel_rejects_missing_sections():
    with pytest.raises(ValueError, match="missing advisor section"):
        parse_advisor_panel("utility: only one line", CANDS)


def test_parse_user_turn_extracts_choice():
    turn = parse_user_turn("I'm going with AMZN this time.", CANDS)
    assert turn["choice"] == "AMZN"
    assert turn["msg"].startswith("I'm going")


def test_parse_user_turn_without_ticker_returns_empty_choice():
    assert parse_user_turn("I need to think about it.", CANDS)["choice"] == ""


def test_parse_user_turn_rejects_empty_text():
    with pytest.raises(ValueError, match="empty"):
        parse_user_turn("   ", CANDS)


def test_parse_critique_accepts_ok():
    assert parse_critique('{"ok": true, "violations": []}') == {
        "ok": True, "violations": []
    }


def test_parse_critique_collects_violations():
    result = parse_critique('{"ok": false, "violations": ["future price used"]}')
    assert result["ok"] is False
    assert result["violations"] == ["future price used"]


def test_parse_critique_of_unparseable_text_is_a_violation():
    result = parse_critique("the model rambled")
    assert result["ok"] is False
    assert result["violations"]


def test_parse_coordinator_reads_accept():
    assert parse_coordinator('{"accept": true, "reason": "ok"}') == {
        "accept": True, "reason": "ok"
    }


def test_parse_coordinator_rejects_on_unparseable_output():
    result = parse_coordinator("blah")
    assert result["accept"] is False
    assert result["reason"]


def test_parse_onboarding_reads_alternating_turns():
    turns = parse_onboarding(
        "advisor: What do you do?\nuser: I teach.\n"
        "advisor: And risk?\nuser: I get nervous.\n"
    )
    assert [t["role"] for t in turns] == ["advisor", "user", "advisor", "user"]
    assert turns[1]["content"] == "I teach."


def test_parse_onboarding_rejects_empty_text():
    with pytest.raises(ValueError, match="could not parse onboarding"):
        parse_onboarding("   ")


def test_render_user_prompt_includes_the_payload():
    text = render_user_prompt(EvidenceBundle(role="market_narrator",
                                             payload={"step": 3}))
    assert "step" in text and "3" in text


def test_critic_violations_are_normalised_across_vendor_formats():
    # Four vendors write "a list of problems" four different ways; the schema
    # stores strings, so none of these shapes may fail the run.
    def viol(value):
        return parse_critique(json.dumps({"ok": False, "violations": value}))["violations"]

    assert viol(["a", "b"]) == ["a", "b"]
    assert viol([["recorded_action_altered", "the choice is Verizon"]]) == [
        "recorded_action_altered: the choice is Verizon"]
    assert viol("single") == ["single"]
    assert viol([{"code": "x", "why": "y"}]) == ["code=x why=y"]
    assert viol(None) == []
    assert all(isinstance(v, str) for v in viol([["a", "b"], "c", {"d": 1}]))


def test_both_arms_share_one_advisor_pick_rule():
    """An instruction present in one arm and missing from the other is not an
    architectural difference, but the paired comparison reads it as one. The
    single-agent prompt carried its own copy until the two drifted apart."""
    from conv_finre_plus.generation.pipeline_single import _system_for
    from conv_finre_plus.generation.roles import ADVISOR_PICK_RULE, system_prompt

    assert ADVISOR_PICK_RULE in system_prompt("advisors")
    for mode in ("realization", "simulation"):
        assert ADVISOR_PICK_RULE in _system_for(mode)
