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


def test_when_every_mention_looks_backward_the_last_one_stands():
    # Better a guess than nothing: the turn still has to resolve to something.
    assert resolve_asset("After all that time with Merck, unlike Tesla.",
                         CANDS) in {"MRK", "TSLA"}


def test_find_assets_positions_span_the_surface_form():
    # The span must cover the words actually written: "Verizon" is seven
    # characters where VZ is two, and measuring by the ticker's length puts
    # the following window inside the company's own name.
    text = "Verizon then Simon Property Group"
    spans = find_assets_with_positions(text, CANDS)
    assert [t for t, _, _ in spans] == ["VZ", "SPG"]
    for ticker, start, end in spans:
        assert text[start:end] in ("Verizon", "Simon Property Group")


def test_a_dismissal_belongs_to_the_asset_it_follows():
    text = ("I'm going with Verizon — Simon Property Group's run is nice, "
            "but I want something calmer.")
    assert resolve_asset(text, CANDS) == "VZ"


# Every row is a shape seen in the generated corpus. The choice is the asset
# attached to a commitment; assets that trail a backward-looking phrase, sit on
# the losing side of a comparison, or follow a refused commitment are not it.
COMMITMENT_CASES = [
    ("I'm going with Simon Property Group after sticking with Merck.", "SPG"),
    ("I know Simon and Linde sound safer, but I'm going with Merck.", "MRK"),
    ("I'm staying with Simon Property Group — switching to Procter & Gamble "
     "feels like giving up.", "SPG"),
    ("I'm putting my money in Exxon Mobil rather than chasing Tesla's speed.", "XOM"),
    ("Even with Tesla ripping higher, Linde's calm week is where my money stays.", "LIN"),
    ("Verizon remains the holding I'm committing to.", "VZ"),
    ("I'm not going with Tesla — Amazon is my pick.", "AMZN"),
    ("I'm picking Amazon over Tesla.", "AMZN"),
    ("I'll take Amazon instead of Tesla.", "AMZN"),
    ("I considered Amazon but I am going with Exxon Mobil.", "XOM"),
    # "over" reads as a comparison only between two mentions, or every
    # "up 5% over the past week" would disqualify the asset after it.
    ("Tesla is up 5% over the past week, so I'm going with Tesla.", "TSLA"),
    ("I want Tesla.", "TSLA"),
]


@pytest.mark.parametrize("text,expected", COMMITMENT_CASES)
def test_the_committed_asset_is_the_one_resolved(text, expected):
    assert resolve_asset(text, CANDS) == expected


def test_when_every_mention_is_set_aside_the_last_one_stands():
    # Better a guess than nothing: the turn still has to resolve to something.
    assert resolve_asset("After all that time with Merck, unlike Tesla.",
                         CANDS) in {"MRK", "TSLA"}
