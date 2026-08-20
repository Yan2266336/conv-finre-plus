import pytest

from conv_finre_plus.common.tickers import (
    COMPANY_ALIASES, bare_symbols, company_name, find_assets,
    find_assets_with_positions, name_map, resolve_asset, speak_company_names,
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


def test_bare_symbols_finds_symbols_but_not_names():
    assert bare_symbols("I'm going with XOM. Exxon Mobil is steady.", CANDS) == ["XOM"]
    assert bare_symbols("Amazon and Tesla look good", CANDS) == []


def test_bare_symbols_ignores_prices_and_longer_words():
    assert bare_symbols("the PGA tour costs $230.98", CANDS) == []


def test_speak_company_names_rewrites_every_bare_symbol():
    said = speak_company_names("Stick with TSLA, then VZ.", CANDS)
    assert said == "Stick with Tesla, then Verizon."
    assert bare_symbols(said, CANDS) == []


def test_speak_company_names_leaves_clean_text_untouched():
    clean = "Amazon offers growth; Verizon offers stability."
    assert speak_company_names(clean, CANDS) == clean


def test_rewriting_preserves_which_asset_the_text_commits_to():
    # The rewrite must not change what downstream parsing reads out of the turn.
    text = "I considered Amazon but I'm going with XOM."
    assert resolve_asset(speak_company_names(text, CANDS), CANDS) == "XOM"


def test_a_turn_that_commits_first_and_reminisces_after():
    # Taking the last asset mentioned reads this as a vote for Merck, which is
    # the opposite of what the sentence says. Seen 5 times in a 966-turn run.
    text = ("I'm going with Simon Property Group. Its mix of growth and income "
            "fits my goals, and I'm ready for something new after sticking "
            "with Merck for a while.")
    assert resolve_asset(text, CANDS) == "SPG"


def test_a_rejected_alternative_is_not_the_choice():
    assert resolve_asset("I'm picking Amazon over Tesla this week.", CANDS) == "AMZN"
    assert resolve_asset("I'll take Amazon instead of Tesla.", CANDS) == "AMZN"
    assert resolve_asset("Verizon rather than Tesla for me.", CANDS) == "VZ"


def test_over_inside_a_price_phrase_is_not_a_comparison():
    # "over" only marks a rejected alternative in the gap between two mentions;
    # read broadly it would fire on every "up 5% over the past week".
    text = "Tesla is up 5% over the past week, so I'm going with Tesla."
    assert resolve_asset(text, CANDS) == "TSLA"


def test_a_late_change_of_mind_still_wins():
    assert resolve_asset(
        "I considered Amazon but I am going with Exxon Mobil.", CANDS) == "XOM"


def test_when_every_mention_looks_backward_the_last_one_stands():
    # Better a guess than nothing: the turn still has to resolve to something.
    assert resolve_asset("After all that time with Merck, unlike Tesla.",
                         CANDS) in {"MRK", "TSLA"}


def test_find_assets_positions_line_up_with_the_text():
    text = "Amazon then Tesla"
    pairs = find_assets_with_positions(text, CANDS)
    assert [t for t, _ in pairs] == ["AMZN", "TSLA"]
    assert text[pairs[0][1]:].startswith("Amazon")
    assert text[pairs[1][1]:].startswith("Tesla")
