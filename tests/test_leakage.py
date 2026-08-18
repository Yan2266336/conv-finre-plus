from conv_finre_plus.datasets.conditions import baseline
from conv_finre_plus.datasets.leakage import check_record, check_records

CANDS = ["AMZN", "TSLA", "MRK"]


def _record(messages=None, labels=None, meta=None, prompt=None):
    messages = messages if messages is not None else [
        {"role": "advisor",
         "content": "Panel Discussion - Advisor1: a Advisor2: b Advisor3: c"},
        {"role": "user", "content": "I pick AMZN."},
        {"role": "user", "content": "rank them"},
    ]
    labels = labels or {
        "utility_rank": CANDS, "revealed_rank": CANDS,
        "momentum_rank": CANDS, "safety_rank": CANDS, "user_choice": "AMZN",
    }
    return {
        "id": "User_0_step_2", "user_id": "User_0", "step": 2,
        "date": "2025-08-16", "messages": messages, "labels": labels,
        "meta": meta or {"candidate_tickers": CANDS,
                         "condition": baseline().as_dict(),
                         "choice_sources": ["human_ground_truth"]},
        "prompt": prompt if prompt is not None else "some prompt text",
    }


def test_a_clean_record_has_no_violations():
    assert check_record(_record(), baseline()) == []


def test_forbidden_term_is_caught():
    record = _record(messages=[
        {"role": "user", "content": "My lambda is 0.23 so I pick AMZN."},
        {"role": "user", "content": "rank them"}])
    assert "forbidden_term" in {v.kind for v in check_record(record, baseline())}


def test_forbidden_term_detection_is_case_insensitive():
    record = _record(messages=[
        {"role": "user", "content": "The Z-Score told me to."},
        {"role": "user", "content": "rank them"}])
    assert any(v.kind == "forbidden_term" for v in check_record(record, baseline()))


def test_market_only_must_not_carry_history():
    condition = baseline(history="market_only")
    record = _record(meta={"candidate_tickers": CANDS,
                           "condition": condition.as_dict(),
                           "choice_sources": ["human_ground_truth"]})
    assert "empty_history" in {v.kind for v in check_record(record, condition)}


def test_market_only_with_only_the_instruction_is_clean():
    condition = baseline(history="market_only")
    record = _record(
        messages=[{"role": "user", "content": "rank them"}],
        meta={"candidate_tickers": CANDS, "condition": condition.as_dict(),
              "choice_sources": ["human_ground_truth"]})
    assert check_record(record, condition) == []


def test_onboarding_only_allows_onboarding_but_not_step_pairs():
    condition = baseline(history="onboarding_only")
    clean = _record(
        messages=[{"role": "advisor", "content": "Tell me about work."},
                  {"role": "user", "content": "I teach."},
                  {"role": "system",
                   "content": "The onboarding is complete. "
                              "A panel of experts has joined."},
                  {"role": "user", "content": "rank them"}],
        meta={"candidate_tickers": CANDS, "condition": condition.as_dict(),
              "choice_sources": ["human_ground_truth"]})
    assert check_record(clean, condition) == []


def _wrong_user_record(donor_id="User_1", own_turns=(), body_turn="Donor speaks."):
    condition = baseline(history="wrong_user")
    return condition, _record(
        messages=[{"role": "advisor",
                   "content": "Panel Discussion - Advisor1: a Advisor2: b Advisor3: c"},
                  {"role": "user", "content": body_turn},
                  {"role": "user", "content": "rank them"}],
        meta={"candidate_tickers": CANDS, "condition": condition.as_dict(),
              "choice_sources": ["human_ground_truth"],
              "donor_user_id": donor_id,
              "own_turn_texts": list(own_turns)})


def test_wrong_user_with_a_real_donor_is_clean():
    condition, record = _wrong_user_record(own_turns=["I pick AMZN."])
    assert check_record(record, condition) == []


def test_wrong_user_sharing_a_ticker_is_not_a_leak():
    """Two users picking AMZN is a coincidence among 10 candidates, not a leak."""
    condition, record = _wrong_user_record(
        own_turns=["I pick AMZN."], body_turn="I pick AMZN too, different words.")
    assert check_record(record, condition) == []


def test_wrong_user_replaying_the_targets_own_utterance_is_a_leak():
    condition, record = _wrong_user_record(
        own_turns=["I pick AMZN."], body_turn="I pick AMZN.")
    assert "own_history_in_wrong_user" in {
        v.kind for v in check_record(record, condition)}


def test_wrong_user_with_the_target_as_donor_is_a_leak():
    condition, record = _wrong_user_record(donor_id="User_0")
    assert "own_history_in_wrong_user" in {
        v.kind for v in check_record(record, condition)}


def test_wrong_user_without_a_recorded_donor_is_a_leak():
    condition, record = _wrong_user_record(donor_id=None)
    record["meta"]["donor_user_id"] = None
    assert "own_history_in_wrong_user" in {
        v.kind for v in check_record(record, condition)}


def test_label_sequence_must_not_appear_in_the_prompt():
    record = _record(prompt="the best order is AMZN, TSLA, MRK obviously")
    assert "label_in_prompt" in {v.kind for v in check_record(record, baseline())}


def test_simulated_choice_source_is_rejected_for_task_a():
    record = _record(meta={"candidate_tickers": CANDS,
                           "condition": baseline().as_dict(),
                           "choice_sources": ["simulated"]})
    assert "choice_source_mismatch" in {v.kind for v in check_record(record, baseline())}


def test_check_records_aggregates_across_the_batch():
    bad = _record(messages=[{"role": "user", "content": "gamma is high"},
                            {"role": "user", "content": "rank them"}])
    violations = check_records([_record(), bad], baseline())
    assert len(violations) == 1
    assert violations[0].record_id == "User_0_step_2"


def test_violation_carries_useful_detail():
    bad = _record(messages=[{"role": "user", "content": "my lambda is 0.2"},
                            {"role": "user", "content": "rank them"}])
    violation = check_record(bad, baseline())[0]
    assert violation.record_id == "User_0_step_2"
    assert "lambda" in violation.detail.lower()
