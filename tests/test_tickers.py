import pytest

from conv_finre_plus.common.tickers import (
    COMPANY_ALIASES, company_name, find_assets, name_map, resolve_asset,
    unknown_tickers,
)

CANDS = ["AMZN", "JPM", "LIN", "MMM", "MRK", "PG", "SPG", "TSLA", "VZ", "XOM"]


def test_every_benchmark_ticker_has_a_name():
    assert unknown_tickers(CANDS) == []


def test_company_name_falls_back_to_the_symbol():
    assert company_name("AMZN") == "Amazon"
    assert company_name("NVDA") == "NVDA"
    assert unknown_tickers(["NVDA"]) == ["NVDA"]


def test_name_map_covers_the_candidates():
    mapping = name_map(CANDS)
    assert set(mapping) == set(CANDS)
    assert mapping["VZ"] == "Verizon"


def test_resolves_a_company_name():
    assert resolve_asset("I have chosen Amazon this week.", CANDS) == "AMZN"


def test_resolves_a_bare_symbol_too():
    """Older conversations name symbols; both forms must still parse."""
    assert resolve_asset("I will take AMZN.", CANDS) == "AMZN"


def test_takes_the_last_mention_as_the_commitment():
    assert resolve_asset(
        "Merck caught my eye but I am going with Verizon.", CANDS) == "VZ"


def test_longest_surface_form_wins():
    """'Simon Property Group' must not be truncated to a shorter match."""
    assert resolve_asset("Simon Property Group looks steady.", CANDS) == "SPG"


def test_handles_punctuated_and_abbreviated_names():
    assert resolve_asset("Procter & Gamble is safest.", CANDS) == "PG"
    assert resolve_asset("P&G is safest.", CANDS) == "PG"
    assert resolve_asset("ExxonMobil held up.", CANDS) == "XOM"
    assert resolve_asset("J.P. Morgan is the bank one.", CANDS) == "JPM"


def test_numeric_company_name_is_matched():
    assert resolve_asset("I put money into 3M.", CANDS) == "MMM"


def test_prices_are_not_mistaken_for_assets():
    assert resolve_asset("The price rose to $230.98 today.", CANDS) is None


def test_a_symbol_inside_a_longer_word_is_not_a_match():
    assert resolve_asset("The PGA tour is unrelated.", CANDS) != "PG"


def test_find_assets_returns_every_mention_in_order():
    found = find_assets("Tesla ran hard, Merck less so, I took Verizon.", CANDS)
    assert found == ["TSLA", "MRK", "VZ"]


def test_empty_inputs():
    assert resolve_asset("", CANDS) is None
    assert find_assets("Amazon", []) == []


def test_aliases_all_resolve_to_their_ticker():
    for ticker, aliases in COMPANY_ALIASES.items():
        for alias in aliases:
            assert resolve_asset(f"I picked {alias}.", [ticker]) == ticker
