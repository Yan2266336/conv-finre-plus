import pytest

from conv_finre_plus.analysis.metrics_dialog import (
    action_consistency,
    leakage_scan,
    market_factuality,
    profile_faithfulness,
)
from conv_finre_plus.common.schemas import SnapshotEntry

CANDS = ["AMZN", "TSLA", "LIN"]


def _snapshot():
    return {
        "AMZN": SnapshotEntry(mu=0.0065, var=0.000136, mdd=0.0082, ret_7d=0.039,
                              vol=0.0117, current_price=230.98,
                              price_trend=[222.31, 230.98]),
        "TSLA": SnapshotEntry(mu=0.0081, var=0.000195, mdd=0.0154, ret_7d=0.049,
                              vol=0.0139, current_price=335.58,
                              price_trend=[319.91, 335.58]),
    }


def test_leakage_scan_finds_forbidden_terms():
    assert "lambda" in leakage_scan("Your lambda is high.")
    assert "z-score" in leakage_scan("The Z-SCORE says so.")


def test_leakage_scan_of_clean_text_is_empty():
    assert leakage_scan("AMZN climbed steadily this week.") == []


def test_market_factuality_accepts_grounded_numbers():
    result = market_factuality("AMZN closed at $230.98 this week.", _snapshot())
    assert result["n_numbers"] >= 1
    assert result["unsupported_rate"] == pytest.approx(0.0)


def test_market_factuality_flags_invented_numbers():
    assert market_factuality("AMZN closed at $999.99 this week.",
                             _snapshot())["unsupported_rate"] > 0.0


def test_market_factuality_of_text_without_numbers():
    result = market_factuality("AMZN looks steady.", _snapshot())
    assert result["n_numbers"] == 0
    assert result["unsupported_rate"] == 0.0


def test_action_consistency_rewards_the_recorded_choice():
    assert action_consistency("I'll take AMZN.", "AMZN", CANDS) == pytest.approx(1.0)


def test_action_consistency_punishes_a_different_choice():
    assert action_consistency("I'll take TSLA.", "AMZN", CANDS) == pytest.approx(0.0)


def test_action_consistency_of_an_unnamed_choice():
    assert action_consistency("I need more time.", "AMZN", CANDS) == pytest.approx(0.0)


def test_profile_faithfulness_counts_grounded_terms():
    assert profile_faithfulness("I work in education and rent my home.",
                                ["education", "rent", "student loans"]) == \
           pytest.approx(2 / 3)


def test_profile_faithfulness_of_no_terms_is_one():
    assert profile_faithfulness("anything", []) == pytest.approx(1.0)
