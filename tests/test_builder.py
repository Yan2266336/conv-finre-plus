import json
import os

import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory
from conv_finre_plus.common.questionnaire import RISK_ITEMS
from conv_finre_plus.datasets.builder import (
    DatasetInputs,
    build_condition_records,
    write_jsonl,
)
from conv_finre_plus.datasets.conditions import baseline
from conv_finre_plus.datasets.instructions import build_step_instruction
from conv_finre_plus.datasets.leakage import check_records
from conv_finre_plus.generation.adapters import from_legacy_user_conversation

RAW = "data/market/multi_assets_20251017.json"
LEGACY_DIR = "../user_conversation"


@pytest.fixture(scope="module")
def inputs():
    if not os.path.isdir(LEGACY_DIR):
        pytest.skip("legacy user_conversation/ not available")
    convs = {}
    for i in range(3):
        h = os.path.join(LEGACY_DIR, f"User_{i}_conversation_history.json")
        s = os.path.join(LEGACY_DIR, f"User_{i}_conversation_select.json")
        if os.path.exists(h):
            convs[f"User_{i}"] = from_legacy_user_conversation(h, s, f"User_{i}")

    tape = build_tape_from_raw_json(RAW)
    trajectories, priors, risk = {}, {}, {}
    for uid, conv in convs.items():
        selections = [{"step": s.step, "asset": s.user_turn.choice} for s in conv.steps]
        trajectories[uid] = build_trajectory(tape, selections, tape.tickers)
        priors[uid] = (0.2, 0.1)
        risk[uid] = {item: 0.5 for item in RISK_ITEMS}
    return DatasetInputs(conversations=convs, tape=tape, trajectories=trajectories,
                         priors=priors, risk_scores=risk)


def test_instruction_uses_the_full_history_wording():
    tape = build_tape_from_raw_json(RAW)
    msg = build_step_instruction(tape.snapshot(1), tape.tickers, 1, "2025-08-15", "full")
    assert msg["role"] == "user"
    assert "Based on the FULL conversation above" in msg["content"]
    assert '"final_rank"' in msg["content"]


def test_instruction_uses_the_no_history_wording():
    tape = build_tape_from_raw_json(RAW)
    msg = build_step_instruction(tape.snapshot(1), tape.tickers, 1,
                                 "2025-08-15", "onboarding_only")
    assert "Based ONLY on the onboarding conversation above" in msg["content"]


def test_records_have_one_row_per_user_step(inputs):
    records = build_condition_records(inputs, baseline())
    assert len(records) == len(inputs.conversations) * 23
    assert records[0]["id"] == "User_0_step_1"


def test_record_schema_is_backward_compatible(inputs):
    record = build_condition_records(inputs, baseline())[0]
    for key in ("id", "user_id", "step", "date", "messages", "labels",
                "meta", "prompt"):
        assert key in record
    assert record["messages"][-1]["role"] == "user"
    assert record["meta"]["candidate_tickers"] == inputs.tape.tickers


def test_meta_carries_the_full_condition(inputs):
    condition = baseline(history="recent_3", sign="constrained")
    record = build_condition_records(inputs, condition)[0]
    assert record["meta"]["condition"]["history"] == "recent_3"
    assert record["meta"]["condition"]["sign"] == "constrained"
    assert record["meta"]["tape_id"] == inputs.tape.tape_id


def test_labels_carry_the_added_fields(inputs):
    labels = build_condition_records(inputs, baseline())[0]["labels"]
    for key in ("utility_rank", "revealed_rank", "momentum_rank", "safety_rank",
                "user_choice", "utility_scores", "revealed_scores",
                "u_best", "u_worst", "lambda_constrained", "lambda_free"):
        assert key in labels


def test_message_count_grows_with_the_step_under_full_history(inputs):
    records = build_condition_records(inputs, baseline())
    by_step = {r["step"]: len(r["messages"]) for r in records if r["user_id"] == "User_0"}
    assert by_step[3] - by_step[1] == 4


def test_market_only_carries_only_the_instruction(inputs):
    records = build_condition_records(inputs, baseline(history="market_only"))
    assert all(len(r["messages"]) == 1 for r in records)


def test_every_history_mode_passes_the_leakage_gate(inputs):
    for history in ("full", "market_only", "onboarding_only", "recent_3",
                    "recent_5", "shuffled", "wrong_user", "contradictory"):
        condition = baseline(history=history)
        records = build_condition_records(inputs, condition)
        assert check_records(records, condition) == [], history


def test_write_jsonl_roundtrips(inputs, tmp_path):
    records = build_condition_records(inputs, baseline())
    path = tmp_path / "out.jsonl"
    write_jsonl(records, path)
    loaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == len(records)
    assert loaded[0]["id"] == records[0]["id"]


def test_the_profile_control_shows_the_block_and_the_default_does_not(inputs):
    plain = build_condition_records(inputs, baseline())
    control = build_condition_records(inputs, baseline(counterfactual="profile"))
    assert "questionnaire profile" not in plain[0]["prompt"]
    assert "questionnaire profile" in control[0]["prompt"]


def test_an_intervention_differs_from_its_control_in_one_line(inputs):
    control = build_condition_records(inputs, baseline(counterfactual="profile"))
    arm = build_condition_records(inputs, baseline(counterfactual="vol_tol_up"))
    a, b = control[0]["prompt"].splitlines(), arm[0]["prompt"].splitlines()
    assert len(a) == len(b)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(diff) == 1 and "Risk attitude" in diff[0][1]


def test_each_record_says_what_the_intervention_did(inputs):
    arm = build_condition_records(inputs, baseline(counterfactual="dd_aversion_up"))
    shift = arm[0]["meta"]["intervention"]
    assert shift["item"] == "crash_reaction"
    assert abs(shift["delta"] + 0.34) < 1e-9 and shift["noop"] is False
    control = build_condition_records(inputs, baseline(counterfactual="profile"))
    assert control[0]["meta"]["intervention"]["noop"] is True


def test_intervention_records_pass_the_leakage_gate(inputs):
    cond = baseline(counterfactual="horizon_up")
    assert check_records(build_condition_records(inputs, cond), cond) == []


def test_conditions_without_an_intervention_carry_no_intervention_field(inputs):
    """Keeps every previously built dataset byte-identical on rebuild."""
    assert "intervention" not in build_condition_records(inputs, baseline())[0]["meta"]
