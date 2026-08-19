import pytest

from conv_finre_plus.analysis.dialogue_stats import (
    RISK_LEXICON,
    arm_comparison,
    distinct_n,
    information_density,
    semantic_diversity,
    type_token_ratio,
)


def test_risk_lexicon_is_non_trivial():
    assert len(RISK_LEXICON) >= 8
    assert "volatility" in RISK_LEXICON and "drawdown" in RISK_LEXICON


def test_information_density_counts_risk_terms():
    result = information_density("I worry about volatility and drawdown risk.")
    assert result["n_risk_terms"] >= 3
    assert 0.0 < result["risk_term_rate"] <= 1.0


def test_information_density_of_neutral_text():
    result = information_density("I will take that one this week.")
    assert result["n_risk_terms"] == 0
    assert result["risk_term_rate"] == pytest.approx(0.0)


def test_information_density_counts_numbers():
    assert information_density("It rose 3.9% to $230.98 today.")["n_numbers"] == 2


def test_information_density_of_empty_text():
    result = information_density("")
    assert result["n_tokens"] == 0
    assert result["risk_term_rate"] == 0.0


def test_type_token_ratio_of_unique_words_is_one():
    assert type_token_ratio("alpha beta gamma delta") == pytest.approx(1.0)


def test_type_token_ratio_of_repeated_words_is_low():
    assert type_token_ratio("same same same same") == pytest.approx(0.25)


def test_distinct_n_of_identical_texts_is_low():
    assert distinct_n(["a b c", "a b c", "a b c"], n=2) < 0.5


def test_distinct_n_of_varied_texts_is_high():
    assert distinct_n(["a b c", "d e f", "g h i"], n=2) == pytest.approx(1.0)


def test_semantic_diversity_of_identical_texts_is_zero():
    assert semantic_diversity(["the market rose"] * 4) == pytest.approx(0.0, abs=1e-9)


def test_semantic_diversity_of_unrelated_texts_is_high():
    assert semantic_diversity(["equity markets rallied strongly",
                               "bond yields collapsed overnight",
                               "commodity supply chains tightened"]) > 0.8


def test_semantic_diversity_needs_two_texts():
    assert semantic_diversity(["only one"]) == pytest.approx(0.0)


def test_arm_comparison_reports_every_dimension():
    single = {f"c{i}": f"I will take it. option {i}" for i in range(8)}
    multi = {f"c{i}": f"Given the volatility and drawdown risk I will take it. "
                      f"option {i}" for i in range(8)}
    frame = arm_comparison(single, multi)
    assert set(frame["dimension"]) >= {
        "n_tokens", "risk_term_rate", "type_token_ratio",
        "distinct_2", "semantic_diversity"}
    for column in ("single_agent", "multi_agent", "diff", "p_value"):
        assert column in frame.columns


def test_arm_comparison_detects_higher_risk_term_density():
    """The §5.7 worry: multi-agent may just make preference cues more explicit."""
    single = {f"c{i}": "I will take it." for i in range(8)}
    multi = {f"c{i}": "Given the volatility and drawdown risk I will take it."
             for i in range(8)}
    row = arm_comparison(single, multi)
    row = row[row["dimension"] == "risk_term_rate"].iloc[0]
    assert row["multi_agent"] > row["single_agent"]
    assert row["diff"] > 0


def test_arm_comparison_needs_shared_ids():
    with pytest.raises(ValueError, match="no shared"):
        arm_comparison({"a": "x"}, {"b": "y"})
