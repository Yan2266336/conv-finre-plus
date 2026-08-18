import pytest

from conv_finre_plus.common.schemas import (
    AdvisorPanel, AdvisorTurn, Conversation, GenerationInfo, MarketInfo,
    PreferenceEstimate, SnapshotEntry, SourceInfo, StepRecord, UserTurn,
)
from conv_finre_plus.datasets.history import (
    HistoryContext,
    build_history_messages,
    pick_wrong_user,
    select_contradictory_steps,
)
from conv_finre_plus.datasets.render import ONBOARDING_MARKER

CANDS = ["AMZN", "TSLA"]


def _entry():
    return SnapshotEntry(mu=0.01, var=1e-4, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _step(i, choice):
    return StepRecord(
        step=i, date=f"2025-08-{i:02d}",
        market_snapshot={t: _entry() for t in CANDS},
        preference_used_in_generation=PreferenceEstimate(
            protocol="oracle", sign="constrained",
            lambda_value=0.2, gamma_value=0.1, n_evidence_steps=6),
        advisor_panel=AdvisorPanel(
            utility_advisor=AdvisorTurn(msg=f"u{i}", rank=CANDS),
            momentum_advisor=AdvisorTurn(msg=f"m{i}", rank=CANDS),
            safety_advisor=AdvisorTurn(msg=f"s{i}", rank=CANDS)),
        user_turn=UserTurn(msg=f"user says {i}", choice=choice,
                           choice_source="human_ground_truth"),
    )


def _conv(user_id="User_0", choices=None):
    choices = choices or ["AMZN"] * 6
    return Conversation(
        user_id=user_id, user_name=user_id,
        source=SourceInfo(kind="human"),
        generation=GenerationInfo(arch="multi_agent", mode="realization",
                                  config_fingerprint="x"),
        market=MarketInfo(tape_id="t", candidates=CANDS),
        onboarding=[{"role": "advisor", "content": "hi"},
                    {"role": "user", "content": "hello"}],
        steps=[_step(i, choices[i - 1]) for i in range(1, 7)],
    )


def _ctx(conv=None, donors=None, ranks=None):
    conv = conv or _conv()
    return HistoryContext(
        conversation=conv,
        donors=donors or {},
        utility_ranks_by_step=ranks or {i: CANDS for i in range(1, 7)},
    )


def test_market_only_is_empty():
    assert build_history_messages("market_only", _ctx(), step=4) == []


def test_onboarding_only_stops_at_the_marker():
    msgs = build_history_messages("onboarding_only", _ctx(), step=4)
    assert [m["role"] for m in msgs] == ["advisor", "user", "system"]
    assert msgs[-1]["content"] == ONBOARDING_MARKER


def test_full_includes_every_earlier_step():
    msgs = build_history_messages("full", _ctx(), step=4)
    assert len(msgs) == 2 + 1 + 6
    assert msgs[3]["content"].startswith("Panel Discussion - Advisor1: u1")
    assert msgs[-1]["content"] == "user says 3"


def test_full_at_step_1_has_no_completed_steps():
    msgs = build_history_messages("full", _ctx(), step=1)
    assert len(msgs) == 3
    assert msgs[-1]["content"] == ONBOARDING_MARKER


def test_recent_3_keeps_only_the_last_three_steps():
    msgs = build_history_messages("recent_3", _ctx(), step=6)
    assert len(msgs) == 2 + 1 + 6
    assert msgs[3]["content"].startswith("Panel Discussion - Advisor1: u3")


def test_recent_5_keeps_only_the_last_five_steps():
    msgs = build_history_messages("recent_5", _ctx(), step=6)
    assert len(msgs) == 2 + 1 + 10
    assert msgs[3]["content"].startswith("Panel Discussion - Advisor1: u1")


def test_shuffled_preserves_the_multiset_but_changes_order():
    ctx = _ctx()
    full = build_history_messages("full", ctx, step=6)
    shuffled = build_history_messages("shuffled", ctx, step=6, seed=1)
    assert sorted(m["content"] for m in full) == sorted(m["content"] for m in shuffled)
    assert [m["content"] for m in full] != [m["content"] for m in shuffled]


def test_shuffled_keeps_advisor_before_user_within_each_pair():
    msgs = build_history_messages("shuffled", _ctx(), step=6, seed=1)
    assert [m["role"] for m in msgs[3:]] == ["advisor", "user"] * 5


def test_shuffled_is_deterministic_given_a_seed():
    ctx = _ctx()
    a = build_history_messages("shuffled", ctx, step=6, seed=3)
    assert a == build_history_messages("shuffled", ctx, step=6, seed=3)
    assert a != build_history_messages("shuffled", ctx, step=6, seed=4)


def test_wrong_user_uses_a_donor_history_but_own_onboarding():
    donor = _conv("User_1")
    for s in donor.steps:
        s.user_turn.msg = f"donor says {s.step}"
    msgs = build_history_messages("wrong_user", _ctx(donors={"User_1": donor}), step=4)
    assert msgs[0]["content"] == "hi"
    assert msgs[-1]["content"] == "donor says 3"


def test_wrong_user_without_a_donor_raises():
    with pytest.raises(ValueError, match="no donor"):
        build_history_messages("wrong_user", _ctx(), step=4)


def test_pick_wrong_user_never_returns_the_target():
    ids = ["User_0", "User_1", "User_2"]
    for uid in ids:
        for seed in range(10):
            assert pick_wrong_user(uid, ids, seed=seed) != uid


def test_pick_wrong_user_is_deterministic():
    ids = ["User_0", "User_1", "User_2"]
    assert pick_wrong_user("User_0", ids) == pick_wrong_user("User_0", ids)


def test_pick_wrong_user_needs_two_users():
    with pytest.raises(ValueError, match="at least 2 users"):
        pick_wrong_user("User_0", ["User_0"])


def test_contradictory_selects_the_least_utility_aligned_steps():
    conv = _conv(choices=["TSLA", "AMZN", "TSLA", "AMZN", "AMZN", "AMZN"])
    ctx = _ctx(conv=conv, ranks={i: ["AMZN", "TSLA"] for i in range(1, 7)})
    assert select_contradictory_steps(ctx, step=6, k=2) == [1, 3]


def test_contradictory_history_uses_those_steps():
    conv = _conv(choices=["TSLA", "AMZN", "TSLA", "AMZN", "AMZN", "AMZN"])
    ctx = _ctx(conv=conv, ranks={i: ["AMZN", "TSLA"] for i in range(1, 7)})
    msgs = build_history_messages("contradictory", ctx, step=6)
    # steps 1 and 3 are genuinely contradictory; step 2 fills up to k=3
    assert len(msgs) == 2 + 1 + 6
    assert msgs[-1]["content"] == "user says 3"


def test_contradictory_keeps_a_fixed_history_length():
    """Padding to k keeps history length constant across users, so the
    condition varies contradiction level and not prompt length."""
    aligned = _conv(choices=["AMZN"] * 6)          # nothing contradictory
    conflicted = _conv(choices=["TSLA"] * 6)       # everything contradictory
    ranks = {i: ["AMZN", "TSLA"] for i in range(1, 7)}
    a = build_history_messages("contradictory", _ctx(conv=aligned, ranks=ranks), step=6)
    b = build_history_messages(
        "contradictory", _ctx(conv=conflicted, ranks=ranks), step=6)
    assert len(a) == len(b) == 2 + 1 + 6


def test_contradictory_prefers_the_worst_ranked_choices():
    conv = _conv(choices=["AMZN", "AMZN", "TSLA", "AMZN", "AMZN", "AMZN"])
    ctx = _ctx(conv=conv, ranks={i: ["AMZN", "TSLA"] for i in range(1, 7)})
    assert 3 in select_contradictory_steps(ctx, step=6, k=1)


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown history mode"):
        build_history_messages("telepathy", _ctx(), step=4)
