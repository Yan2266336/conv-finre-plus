"""Ticker <-> company name resolution.

People discuss stocks by company name, not by symbol, so the generated
dialogue says "Amazon" rather than "AMZN". Everything downstream still keys on
the symbol, which means any text-to-asset lookup has to accept both forms --
otherwise a simulated user saying "Amazon" parses as no choice at all and
silently falls back to whatever sits at the top of the ranking.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

# Primary name first; the rest are accepted spellings seen in natural prose.
COMPANY_ALIASES: Dict[str, List[str]] = {
    "AMZN": ["Amazon", "Amazon.com"],
    "JPM": ["JPMorgan Chase", "JPMorgan", "JP Morgan", "J.P. Morgan"],
    "LIN": ["Linde"],
    "MMM": ["3M"],
    "MRK": ["Merck"],
    "PG": ["Procter & Gamble", "Procter and Gamble", "P&G"],
    "SPG": ["Simon Property Group", "Simon Property"],
    "TSLA": ["Tesla"],
    "VZ": ["Verizon"],
    "XOM": ["Exxon Mobil", "ExxonMobil", "Exxon"],
}


def company_name(ticker: str) -> str:
    """Primary display name, falling back to the symbol for unknown tickers."""
    return COMPANY_ALIASES.get(ticker.upper(), [ticker])[0]


def unknown_tickers(candidates: Sequence[str]) -> List[str]:
    """Candidates with no company name on file.

    Callers surface these rather than letting an unnamed ticker quietly appear
    as a bare symbol in dialogue that is supposed to use names throughout.
    """
    return sorted(t for t in candidates if t.upper() not in COMPANY_ALIASES)


def name_map(candidates: Sequence[str]) -> Dict[str, str]:
    """ticker -> display name, for the current candidate set."""
    return {t: company_name(t) for t in candidates}


def _pattern_for(candidates: Sequence[str]) -> re.Pattern:
    """Longest surface form first, so 'Simon Property Group' wins over 'Simon'."""
    forms: List[str] = []
    for ticker in candidates:
        forms.append(ticker)
        forms.extend(COMPANY_ALIASES.get(ticker.upper(), []))
    forms.sort(key=len, reverse=True)
    # A bare symbol needs word boundaries; names may contain '.', '&' and spaces.
    return re.compile(
        "(" + "|".join(re.escape(f) for f in forms) + ")",
        re.IGNORECASE,
    )


def find_assets(text: str, candidates: Sequence[str]) -> List[str]:
    """Every candidate mentioned in the text, in order, as tickers."""
    return [ticker for ticker, _ in find_assets_with_positions(text, candidates)]


def find_assets_with_positions(
    text: str, candidates: Sequence[str]
) -> List[Tuple[str, int]]:
    """Every candidate mentioned, as (ticker, start offset) in order."""
    if not text or not candidates:
        return []
    lookup = {}
    for ticker in candidates:
        lookup[ticker.upper()] = ticker.upper()
        for alias in COMPANY_ALIASES.get(ticker.upper(), []):
            lookup[alias.upper()] = ticker.upper()

    found: List[Tuple[str, int]] = []
    for match in _pattern_for(candidates).finditer(text):
        surface = match.group(1).upper()
        ticker = lookup.get(surface)
        if ticker is None:
            continue
        # A bare symbol must stand alone; a name may sit inside a longer phrase.
        if surface == ticker and not re.fullmatch(
            r"\W*" + re.escape(surface) + r"\W*",
            text[max(0, match.start() - 1):match.end() + 1],
        ) and not _standalone(text, match):
            continue
        found.append((ticker, match.start()))
    return found


def _standalone(text: str, match: re.Match) -> bool:
    before = text[match.start() - 1] if match.start() > 0 else " "
    after = text[match.end()] if match.end() < len(text) else " "
    return not (before.isalnum() or after.isalnum())


# Phrases that introduce a look back at a *previous* holding rather than the
# one being chosen now: "I'm going with Simon Property Group ... after sticking
# with Merck for a while." Taking the last asset mentioned reads that turn as a
# vote for Merck, which is the opposite of what it says.
_LOOKING_BACK = (
    "after", "instead of", "rather than", "compared to", "unlike", "versus",
    "vs.", "despite", "away from", "moving on from", "switching from",
    "used to", "previously", "last time", "before",
)
_LOOKBACK_WINDOW = 45

# Markers that name a rejected alternative: "picking Amazon over Tesla". These
# are only trusted in the short gap between two mentions -- "over" on its own
# is far too common ("up 5% over the past week") to read as a comparison.
_PASSED_OVER = ("over", "instead of", "rather than", "not", "versus", "vs",
                "and away from", "in place of")
_COMPARISON_GAP = 25

# Phrases that mark the asset being chosen. Some lead it ("going with Merck"),
# some trail it ("Verizon is the one I'm holding"), so both sides are checked.
_COMMIT_BEFORE = (
    "going with", "go with", "staying with", "stay with", "sticking with",
    "stick with", "putting my money in", "putting my money on", "money in",
    "money on", "i'll take", "ill take", "i am taking", "i'm taking",
    "picking", "i pick", "choosing", "i choose", "buying", "i buy",
    "settling on", "settle on", "my pick is", "投", "continuing with",
    "staying in", "moving into", "switching to",
)
_COMMIT_AFTER = (
    "is the one", "is where", "is my pick", "it is", "'s the one",
    "is the name", "gets my money", "is where my money",
)
_COMMIT_BEFORE_WINDOW = 30
_COMMIT_AFTER_WINDOW = 20


_NEGATORS = (" not ", "n't ", " never ", " no ")


def _negated(before: str, cue: str) -> bool:
    """Is the commitment refused? 'not chasing Merck or switching to Exxon.'"""
    head = before[:before.rindex(cue)]
    return any(neg in f" {head} " for neg in _NEGATORS)


def _has_commitment(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - _COMMIT_BEFORE_WINDOW):start].lower()
    after = text[end:end + _COMMIT_AFTER_WINDOW].lower()
    for cue in _COMMIT_BEFORE:
        if cue in before and not _negated(before, cue):
            return True
    return any(cue in after for cue in _COMMIT_AFTER)


def _is_reminiscence(text: str, start: int) -> bool:
    window = text[max(0, start - _LOOKBACK_WINDOW):start].lower()
    return any(phrase in window for phrase in _LOOKING_BACK)


def _is_passed_over(text: str, start: int, prev_end: int) -> bool:
    if prev_end < 0 or start - prev_end > _COMPARISON_GAP:
        return False
    gap = text[prev_end:start].lower()
    return any(f" {marker} " in f" {gap.strip()} " for marker in _PASSED_OVER)


def resolve_asset(text: str, candidates: Sequence[str]) -> Optional[str]:
    """The candidate this text commits to.

    An investor's turn names the asset they chose and then, often, the ones
    they passed over: "I'm going with Merck -- it doesn't feel as wild as
    Tesla." Neither the first nor the last mention is reliably the choice, so
    what is looked for is the mention attached to a commitment ("going with",
    "staying with", "is the one"), which may sit on either side of it.
    Mentions trailing a backward-looking or dismissive phrase are set aside.
    When nothing commits, the last mention stands -- the turn has to resolve
    to something.
    """
    mentions = find_assets_with_positions(text, candidates)
    if not mentions:
        return None

    committed, plain, prev_end = [], [], -1
    for ticker, start in mentions:
        end = start + len(ticker)
        rejected = (_is_reminiscence(text, start)
                    or _is_passed_over(text, start, prev_end))
        prev_end = end
        if rejected:
            continue
        if _has_commitment(text, start, end):
            committed.append(ticker)
        else:
            plain.append(ticker)
    if committed:
        return committed[0]
    if plain:
        return plain[-1]
    return mentions[-1][0]


def _symbol_pattern(candidates: Sequence[str]) -> re.Pattern:
    syms = sorted({t.upper() for t in candidates}, key=len, reverse=True)
    return re.compile(r"(" + "|".join(re.escape(s) for s in syms) + r")")


def bare_symbols(text: str, candidates: Sequence[str]) -> List[str]:
    """Ticker symbols written out as symbols, in order of appearance.

    Case-sensitive on purpose: "PG" is the symbol, "Pg" is a typo of a word,
    and folding case would flag ordinary prose. Standalone-only, so "$230.98"
    and "PGA" are not symbols.
    """
    if not text or not candidates:
        return []
    return [m.group(1) for m in _symbol_pattern(candidates).finditer(text)
            if _standalone(text, m)]


def speak_company_names(text: str, candidates: Sequence[str]) -> str:
    """Rewrite bare symbols as company names.

    The prompt asks for names and the model mostly complies, but compliance
    decays as the conversation history grows. This is the deterministic
    backstop: it guarantees the surface form instead of hoping for it.
    """
    if not text or not candidates:
        return text
    return _symbol_pattern(candidates).sub(
        lambda m: (company_name(m.group(1))
                   if _standalone(text, m) else m.group(1)),
        text,
    )


def spoken_symbols(texts: Sequence[str], candidates: Sequence[str]) -> List[str]:
    """Symbols spoken anywhere in a turn, deduplicated and sorted.

    Both generation arms enforce company names through this one function: a
    guard that differed between them would show up in the paired comparison as
    if it were an effect of the architecture.
    """
    return sorted({s for text in texts
                   for s in bare_symbols(text, candidates)})


def name_violation(leaked: Sequence[str]) -> str:
    return ("spoke ticker symbols instead of company names: "
            + ", ".join(leaked) + " (rewritten)")
