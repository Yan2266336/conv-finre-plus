"""Ticker <-> company name resolution.

People discuss stocks by company name, not by symbol, so the generated
dialogue says "Amazon" rather than "AMZN". Everything downstream still keys on
the symbol, which means any text-to-asset lookup has to accept both forms --
otherwise a simulated user saying "Amazon" parses as no choice at all and
silently falls back to whatever sits at the top of the ranking.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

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
    if not text or not candidates:
        return []
    lookup = {}
    for ticker in candidates:
        lookup[ticker.upper()] = ticker.upper()
        for alias in COMPANY_ALIASES.get(ticker.upper(), []):
            lookup[alias.upper()] = ticker.upper()

    found: List[str] = []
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
        found.append(ticker)
    return found


def _standalone(text: str, match: re.Match) -> bool:
    before = text[match.start() - 1] if match.start() > 0 else " "
    after = text[match.end()] if match.end() < len(text) else " "
    return not (before.isalnum() or after.isalnum())


def resolve_asset(text: str, candidates: Sequence[str]) -> Optional[str]:
    """The last candidate mentioned, which is the one being committed to."""
    found = find_assets(text, candidates)
    return found[-1] if found else None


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
