import json

import pytest

from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.generation.evidence import (
    EvidenceViolation,
    GenerationContext,
    for_advisors,
    for_consistency_critic,
    for_coordinator,
    for_market_narrator,
    for_profile_interpreter,
    for_user_realizer,
)


def _entry(mu):
    return SnapshotEntry(mu=mu, var=1e-4, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _ctx():
    return GenerationContext(
        user_id="User_0",
        user_name="Yan Wang",
        profile={"Risk": "moderate"},
        tape_tickers=["AMZN", "TSLA"],
        snapshots_by_step={s: {"AMZN": _entry(0.01 * s), "TSLA": _entry(0.02 * s)}
                           for s in range(1, 6)},
        observed_choices={1: "AMZN", 2: "TSLA", 3: "AMZN", 4: "TSLA", 5: "AMZN"},
        preference=PreferenceEstimate(protocol="oracle", sign="constrained",
                                      lambda_value=0.23, gamma_value=0.13,
                                      n_evidence_steps=5),
        onboarding=[{"role": "advisor", "content": "hi"}],
        step_history=[],
    )


def _flat(payload):
    return json.dumps(payload, default=str).lower()


def test_market_narrator_never_sees_future_snapshots():
    bundle = for_market_narrator(_ctx(), step=3)
    assert sorted(bundle.payload["snapshots"]) == [1, 2, 3]


def test_market_narrator_never_sees_preference():
    text = _flat(for_market_narrator(_ctx(), step=3).payload)
    assert "lambda" not in text and "gamma" not in text


def test_profile_interpreter_sees_only_the_profile():
    assert set(for_profile_interpreter(_ctx()).payload) == {"user_id", "profile"}


def test_user_realizer_in_realization_mode_gets_the_recorded_choice():
    """As a company name: the model echoes the form it is shown, so handing it
    a symbol here puts symbols into prose that should sound spoken."""
    bundle = for_user_realizer(_ctx(), step=3, mode="realization")
    assert bundle.payload["recorded_choice"] == "Amazon"


def test_no_role_is_shown_a_bare_ticker_symbol():
    import json
    import re

    ctx = _ctx()
    pattern = re.compile(r'"(AMZN|TSLA)"')
    for bundle in (for_advisors(ctx, 3),
                   for_market_narrator(ctx, 3),
                   for_user_realizer(ctx, 3, "realization")):
        rendered = json.dumps(bundle.payload, default=str)
        keys_only = re.sub(r'"(AMZN|TSLA)":', '"":', rendered)
        assert not pattern.search(keys_only), bundle.role


def test_user_realizer_in_simulation_mode_hides_current_and_future_choices():
    bundle = for_user_realizer(_ctx(), step=3, mode="simulation")
    assert "recorded_choice" not in bundle.payload
    assert sorted(bundle.payload["past_choices"]) == [1, 2]
    assert set(bundle.payload["past_choices"].values()) == {"Amazon", "Tesla"}


def test_user_realizer_never_sees_preference():
    text = _flat(for_user_realizer(_ctx(), step=3, mode="realization").payload)
    assert "lambda" not in text and "gamma" not in text


def test_advisors_do_see_preference_and_reference_ranks():
    bundle = for_advisors(_ctx(), step=3)
    assert bundle.payload["preference"]["lambda_value"] == pytest.approx(0.23)


def test_realization_without_a_recorded_choice_raises():
    ctx = _ctx()
    ctx.observed_choices.pop(3)
    with pytest.raises(EvidenceViolation, match="needs a recorded choice"):
        for_user_realizer(ctx, step=3, mode="realization")


def test_unknown_mode_raises():
    with pytest.raises(EvidenceViolation, match="unknown mode"):
        for_user_realizer(_ctx(), step=3, mode="peeking")


def test_step_out_of_range_raises():
    with pytest.raises(EvidenceViolation, match="step 9 not available"):
        for_market_narrator(_ctx(), step=9)


def test_bundle_hash_is_stable_and_distinguishes_steps():
    a = for_market_narrator(_ctx(), step=3)
    b = for_market_narrator(_ctx(), step=3)
    c = for_market_narrator(_ctx(), step=4)
    assert a.hash == b.hash != c.hash


def test_critic_and_coordinator_carry_the_draft():
    ctx = _ctx()
    critic = for_consistency_critic(ctx, step=3, draft={"user_msg": "I pick AMZN"})
    assert critic.payload["draft"]["user_msg"] == "I pick AMZN"
    coord = for_coordinator(ctx, step=3, draft={"user_msg": "x"},
                            critique={"violations": ["bad"]})
    assert coord.payload["critique"]["violations"] == ["bad"]


def test_the_investor_sees_the_advice_they_are_answering():
    ctx = _ctx()
    msgs = {"utility_advisor": "I'd point you toward Verizon.",
            "momentum_advisor": "Tesla is the strongest trend.",
            "safety_advisor": "Exxon Mobil is the calmest name."}
    bundle = for_user_realizer(ctx, 1, "realization", advisor_msgs=msgs)
    assert bundle.payload["advice_this_step"] == msgs


def test_the_investor_never_sees_the_reference_ranks():
    # The panel's ranks are the views the benchmark scores against; handing
    # them to the user role would leak the labels into their own evidence.
    ctx = _ctx()
    with pytest.raises(EvidenceViolation, match="prose only"):
        for_user_realizer(ctx, 1, "realization",
                          advisor_msgs={"utility_advisor": ["AMZN", "TSLA"]})


def test_advice_is_absent_when_none_is_supplied():
    ctx = _ctx()
    bundle = for_user_realizer(ctx, 1, "realization")
    assert "advice_this_step" not in bundle.payload
