import pandas as pd

from conv_finre_plus.analysis.rq2_language import (
    candidate_values, claim_supported, extract_claims, judge_profile_consistency,
    numeric_grounding, parse_score, profile_consistency)
from sim_fixtures import make_market


def test_extract_claims():
    text = "Ticker 3 rose 2.5% over the week while Ticker 10 fell -1.2%; Ticker 4 looks calm."
    assert extract_claims(text) == [(3, 2.5, True), (10, -1.2, True)]

    # Test direction word inference
    assert extract_claims("Ticker 2 fell 3%") == [(2, -3.0, True)]
    assert extract_claims("Ticker 4 at 7%") == [(4, 7.0, False)]


def test_candidates_and_support():
    market = make_market()
    vals = candidate_values(market, "A0", window_len=7)
    last_day = (market.close("A0", 6) / market.close("A0", 5) - 1) * 100
    assert any(abs(v - last_day) < 1e-9 for v in vals)
    assert claim_supported(last_day + 0.2, vals)
    assert not claim_supported(last_day + 50, vals)

    # Test sign_known behavior
    assert not claim_supported(-5.0, [5.0])  # sign_known=True (default), different signs
    assert claim_supported(5.0, [-5.0], sign_known=False)  # sign_known=False, magnitudes match


def test_numeric_grounding():
    market = make_market()
    cum = (market.close("A1", 6) / market.close("A1", 0) - 1) * 100
    runs = pd.DataFrame([{"harness": "h", "user_id": "User_0", "run_idx": 0,
                          "status": "complete", "choices": ["A1"], "rets": [0.0],
                          "reasons": [f"Ticker 2 is up {cum:.1f}% and Ticker 1 is up 90%"]}])
    out = numeric_grounding(market, runs).iloc[0]
    assert out["n_claims"] == 2 and out["n_supported"] == 1 and out["unsupported_rate"] == 0.5


def test_judge():
    assert parse_score("Reasoning...\nSCORE: 4") == 4
    assert parse_score("no score") is None
    assert parse_score("SCORE: 10") is None
    assert parse_score("SCORE: 4.5") is None
    seen = []

    def complete(prompt):
        seen.append(prompt)
        return "SCORE: 5"
    assert judge_profile_consistency("- Age?: 25-34", ["a", "b"], complete) == 5
    assert "- Age?: 25-34" in seen[0] and "1. a" in seen[0]
    runs = pd.DataFrame([{"harness": "h", "user_id": "User_0", "run_idx": 0,
                          "status": "complete", "choices": ["A0"], "rets": [0.0],
                          "reasons": ["a"]}])
    frame = profile_consistency(runs, {"User_0": "- Age?: 25-34"}, complete)
    assert frame.iloc[0]["profile_consistency"] == 5


def _runs(users):
    return pd.DataFrame([{"harness": "h", "user_id": u, "run_idx": 0, "status": "complete",
                          "choices": ["A0"], "rets": [0.0], "reasons": [f"reason of {u}"]}
                         for u in users])


def test_judge_cache_avoids_a_second_call(tmp_path):
    """F10: the judge's replies are cached by prompt hash in a JSONL file."""
    cache = tmp_path / "judge_cache.jsonl"
    calls = []

    def complete(prompt):
        calls.append(prompt)
        return "SCORE: 4"
    personas = {"User_0": "- Age?: 25-34"}
    first = profile_consistency(_runs(["User_0"]), personas, complete, cache_path=cache)
    second = profile_consistency(_runs(["User_0"]), personas, complete, cache_path=cache)
    assert len(calls) == 1 and cache.exists()
    assert first.iloc[0]["profile_consistency"] == second.iloc[0]["profile_consistency"] == 4


def test_judge_error_gives_none_not_a_crash(tmp_path):
    def complete(prompt):
        if "User_1" in prompt:
            raise RuntimeError("upstream 500")
        return "SCORE: 3"
    personas = {"User_0": "- persona of User_0", "User_1": "- persona of User_1"}
    frame = profile_consistency(_runs(["User_0", "User_1"]), personas, complete,
                                cache_path=tmp_path / "c.jsonl").set_index("user_id")
    assert frame.loc["User_0", "profile_consistency"] == 3
    assert frame.loc["User_1", "profile_consistency"] is None or \
        pd.isna(frame.loc["User_1", "profile_consistency"])
    assert "upstream 500" in frame.loc["User_1", "error"]
    # a failed call is not cached, so it is retried next time
    lines = (tmp_path / "c.jsonl").read_text().splitlines()
    assert len(lines) == 1


def test_judge_control_uses_a_mismatched_persona():
    seen = []

    def complete(prompt):
        seen.append(prompt)
        return "SCORE: 5" if "persona of User_0" in prompt and "reason of User_0" in prompt \
            else "SCORE: 2"
    personas = {u: f"- persona of {u}" for u in ("User_0", "User_1", "User_2")}
    frame = profile_consistency(_runs(["User_0", "User_2"]), personas, complete,
                                control=True).set_index("user_id")
    assert frame.loc["User_0", "profile_consistency"] == 5
    assert frame.loc["User_0", "profile_consistency_control"] == 2
    # the control for User_0 is the next user in sorted order; User_2 wraps to User_0
    assert any("persona of User_1" in p and "reason of User_0" in p for p in seen)
    assert any("persona of User_0" in p and "reason of User_2" in p for p in seen)
