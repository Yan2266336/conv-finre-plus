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
    return [t for t, _, _ in find_assets_with_positions(text, candidates)]


def find_assets_with_positions(
    text: str, candidates: Sequence[str]
) -> List[Tuple[str, int, int]]:
    """Every candidate mentioned, as (ticker, start, end) in order.

    `end` is the end of the matched surface form, not of the ticker: "Verizon"
    is seven characters where VZ is two, so measuring from the ticker's length
    puts the following window inside the company's own name.
    """
    if not text or not candidates:
        return []
    lookup = {}
    for ticker in candidates:
        lookup[ticker.upper()] = ticker.upper()
        for alias in COMPANY_ALIASES.get(ticker.upper(), []):
            lookup[alias.upper()] = ticker.upper()

    found: List[Tuple[str, int, int]] = []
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
        found.append((ticker, match.start(), match.end()))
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
    "settling on", "settle on", "my pick is", "continuing with",
    "staying in", "moving into", "switching to", "circling back to",
    "back in", "back to", "returning to", "sticking by",
)
_COMMIT_AFTER = (
    "is the one", "is where", "is my pick", "'s the one",
    "is the name", "gets my money", "where the money", "where my money",
    "is still where", "remains the",
)
_COMMIT_BEFORE_WINDOW = 30
_COMMIT_AFTER_WINDOW = 30

# A dismissal usually trails the asset it dismisses: "Linde don't move me",
# "Exxon's run is nice, but". Looking for these *before* a mention instead
# rejects the right asset -- in "not chasing it -- Linde's calm week" the
# dismissal belongs to Tesla but sits in Linde's lookback window.
_DISMISSED_AFTER = (
    "don't move", "doesn't move", "don't pull", "doesn't pull", "can flash",
    "all they want", ", but ", "doesn't tempt", "doesn't sway", "won't",
    "is nice, but", "not the anchor",
)
_DISMISS_AFTER_WINDOW = 60


def _is_dismissed(text: str, end: int, next_start: Optional[int] = None) -> bool:
    # Stop at the next mention: a dismissal belongs to the asset it follows,
    # and "Verizon -- Simon Property Group's run is nice, but" dismisses Simon.
    stop = end + _DISMISS_AFTER_WINDOW
    if next_start is not None:
        stop = min(stop, next_start)
    return any(marker in text[end:max(end, stop)].lower()
               for marker in _DISMISSED_AFTER)


def _flex(cue: str) -> "re.Pattern":
    """Match a cue with up to two words wedged in: 'is where' <- 'is still where'."""
    return re.compile(
        r"\b" + r"\W+(?:\w+\W+){0,2}".join(re.escape(w) for w in cue.split()),
        re.IGNORECASE,
    )


_NEGATORS = (" not ", "n't ", " never ", " no ")


def _negated(before: str, cue: str) -> bool:
    """Is the commitment refused? 'not chasing Merck or switching to Exxon.'"""
    head = before[:before.rindex(cue)]
    return any(neg in f" {head} " for neg in _NEGATORS)


def _has_commitment(
    text: str, start: int, end: int, next_start: Optional[int] = None
) -> bool:
    before = text[max(0, start - _COMMIT_BEFORE_WINDOW):start].lower()
    # A trailing cue belongs to this mention only if no other asset intervenes:
    # in "not going with Tesla -- Amazon is my pick" the cue is Amazon's.
    stop = end + _COMMIT_AFTER_WINDOW
    if next_start is not None:
        stop = min(stop, next_start)
    after = text[end:max(end, stop)]
    for cue in _COMMIT_BEFORE:
        if cue in before and not _negated(before, cue):
            return True
    return any(_flex(cue).search(after) for cue in _COMMIT_AFTER)


def _is_reminiscence(text: str, start: int) -> bool:
    window = text[max(0, start - _LOOKBACK_WINDOW):start].lower()
    return any(phrase in window for phrase in _LOOKING_BACK)


def _is_passed_over(text: str, start: int, prev_end: int) -> bool:
    if prev_end < 0 or start - prev_end > _COMPARISON_GAP:
        return False
    gap = text[prev_end:start].lower()
    return any(f" {marker} " in f" {gap.strip()} " for marker in _PASSED_OVER)


# A concession names the asset being set aside, not the one being urged:
# "While Amazon presents a lower risk profile, Merck's consistent returns make
# it a solid choice." Reading such a line by first mention credits it to
# Amazon, which is the opposite of what it recommends.
_CONCESSIVE = (
    r"\bwhile\b", r"\balthough\b", r"\bthough\b", r"\beven with\b",
    r"\bdespite\b", r"\bgranted\b", r"\badmittedly\b", r"\btrue,",
    r"\byes,", r"\bi understand\b", r"\bi know\b", r"\bi get\b",
    r"\bsure,", r"\bit's tempting\b", r"\bthe pull toward\b",
)
# The clause runs until the contrast that ends it.
_CONCESSION_END = re.compile(r",|\bbut\b|\byet\b|\bhowever\b|;|—|--", re.IGNORECASE)

# A one-sentence recommendation can concede without a marker in front, leaning
# on the contrast that follows instead: "Amazon provides a safer option, but
# Exxon Mobil's low volatility is reassuring." That reading only holds while
# the contrast separates the two mentions and nothing else; in a paragraph
# "but" turns up for its own reasons, and applying the rule there costs more
# than it gains (99.0% to 87.7% on the judged sample). The two kinds of line
# are far apart in length -- around twenty words against a hundred -- so any
# threshold from 30 to 60 gives the same answer.
_CONTRAST = re.compile(r"\bbut\b|\byet\b|\bhowever\b", re.IGNORECASE)
_ONE_SENTENCE_WORDS = 40


def _concessive_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for pattern in _CONCESSIVE:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            end = _CONCESSION_END.search(text, match.end())
            spans.append((match.start(), end.end() if end else len(text)))
    return spans


def advocated_asset(text: str, candidates: Sequence[str]) -> Optional[str]:
    """The asset a piece of advice argues for: the first one it names.

    An advisor is told to make the case for one asset, so it leads with that
    asset and spends the rest of the paragraph on the rivals it is passing
    over. An investor may open with a concession instead ("I know Simon and
    Linde sound safer, but I'm going with Merck"), which is why their turn is
    read by commitment rather than by position -- across the generated corpus
    reading advice by first mention is right 98-99% of the time where reading
    it by commitment falls to 90%, and for investor turns the two swap places,
    100%/94% against 31%.
    """
    mentions = find_assets_with_positions(text, candidates)
    if not mentions:
        return None
    spans = _concessive_spans(text)
    brief = len(text.split()) <= _ONE_SENTENCE_WORDS
    for i, (ticker, start, end) in enumerate(mentions):
        if any(lo <= start < hi for lo, hi in spans):
            continue
        following = mentions[i + 1][1] if i + 1 < len(mentions) else None
        if brief and following is not None and _CONTRAST.search(text, end, following):
            continue
        return ticker
    return mentions[0][0]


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
    for i, (ticker, start, end) in enumerate(mentions):
        next_start = mentions[i + 1][1] if i + 1 < len(mentions) else None
        rejected = (_is_reminiscence(text, start)
                    or _is_passed_over(text, start, prev_end)
                    or _is_dismissed(text, end, next_start))
        prev_end = end
        if rejected:
            continue
        if _has_commitment(text, start, end, next_start):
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
