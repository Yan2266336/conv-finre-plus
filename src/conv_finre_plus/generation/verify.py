"""Semantic check on which asset a line of advice actually recommends.

Three attempts at this with lexical rules each worked until the model found
another phrasing. "While Amazon is safer, Merck..." was caught by skipping
concessive clauses; the next run answered "Amazon is the safest option.
However, Merck ... makes it a more fitting choice", which satisfies every
surface rule while recommending the other asset. The rule was shaping the
output rather than fixing it.

So the reading is delegated to a model that is shown the line and nothing else
-- not the ranking it is being checked against, so it cannot simply agree.
The lexical rule still runs first and settles the easy cases: a line naming one
asset needs no judgement, and paying for one would be waste.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional, Sequence

from ..common.cache import content_hash
from ..common.tickers import COMPANY_ALIASES, company_name, find_assets

VERIFIER_SYSTEM = (
    "You read one line from a financial advisory conversation and report which "
    "single company it settles on. Speakers often mention rivals in order to "
    "set them aside -- report the one being recommended, not one being "
    "dismissed, conceded, or compared against. Answer with exactly one name "
    "from this list: {names}. Reply as JSON: {{\"pick\": \"<name>\"}}."
)


def _name_to_ticker(candidates: Sequence[str]) -> Dict[str, str]:
    out = {}
    for ticker in candidates:
        out[company_name(ticker).lower()] = ticker.upper()
        for alias in COMPANY_ALIASES.get(ticker.upper(), []):
            out[alias.lower()] = ticker.upper()
    return out


class AdviceVerifier:
    """Reads a line of advice with a model when the text is ambiguous."""

    def __init__(self, backend, candidates: Sequence[str], cache=None) -> None:
        self.backend = backend
        self.cache = cache
        self.candidates = list(candidates)
        self._lookup = _name_to_ticker(candidates)
        self._system = VERIFIER_SYSTEM.format(
            names=", ".join(company_name(t) for t in candidates))
        self.calls = 0

    def recommended(self, text: str) -> Optional[str]:
        """The asset this line recommends, or None if it names none."""
        named = set(find_assets(text, self.candidates))
        if not named:
            return None
        if len(named) == 1:
            # Nothing to disambiguate; a judgement here would be waste.
            return next(iter(named))
        self.calls += 1

        def compute() -> str:
            return self.backend.generate(
                system_prompt=self._system, user_prompt=text)

        # The reading of a line does not change between runs, and this fires on
        # nearly every line of multi-agent advice -- 2,862 of 2,898 name more
        # than one asset. Recomputing them all made a cached re-run slower than
        # the original.
        if self.cache is None:
            raw = compute()
        else:
            raw = self.cache.get_or_compute(
                {"role": "advice_verifier", "text": content_hash(text),
                 "model": getattr(self.backend, "model", "unknown")},
                compute,
            )
        try:
            pick = json.loads(re.sub(r"^```\w*|```$", "", raw.strip())).get("pick", "")
        except (json.JSONDecodeError, AttributeError):
            return None
        return self._lookup.get(str(pick).strip().lower())


def advisors_off_pick(
    parsed: Dict[str, Dict[str, str]],
    references,
    candidates: Sequence[str],
    read: Callable[[str], Optional[str]],
) -> List[str]:
    """Advisors whose line recommends something other than their ranking head."""
    heads = {
        "utility_advisor": references.utility_rank[0],
        "momentum_advisor": references.momentum_rank[0],
        "safety_advisor": references.safety_rank[0],
    }
    off = []
    for role, head in heads.items():
        said = read(parsed[role]["msg"])
        if said != head:
            off.append(
                f"{role} argued for "
                f"{company_name(said) if said else 'nothing'} but its ranking "
                f"heads with {company_name(head)}"
            )
    return off
