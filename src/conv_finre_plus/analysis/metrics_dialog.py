"""Automatic dialogue grounding and leakage checks (spec §7.7 part 1)."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

from ..common.schemas import SnapshotEntry
from ..generation.roles import FORBIDDEN_TERMS

_NUMBER = re.compile(r"-?\$?\d+(?:\.\d+)?%?")


def leakage_scan(text: str) -> List[str]:
    lowered = (text or "").lower()
    return [term for term in FORBIDDEN_TERMS if term in lowered]


def _supported_values(snapshot: Dict[str, SnapshotEntry]) -> List[float]:
    values: List[float] = []
    for entry in snapshot.values():
        values.extend([
            entry.current_price, entry.ret_7d * 100.0, entry.vol,
            entry.mdd * 100.0, entry.mu * 100.0,
        ])
        values.extend(entry.price_trend)
    return values


def market_factuality(
    text: str, snapshot: Dict[str, SnapshotEntry], tolerance: float = 0.02
) -> Dict[str, float]:
    """Fraction of numbers in the text with no close match in the snapshot."""
    numbers: List[float] = []
    for token in _NUMBER.findall(text or ""):
        try:
            numbers.append(float(token.replace("$", "").replace("%", "")))
        except ValueError:
            continue
    if not numbers:
        return {"n_numbers": 0.0, "n_supported": 0.0, "unsupported_rate": 0.0}

    supported_values = _supported_values(snapshot)
    supported = sum(
        any(abs(value - reference) <= tolerance * max(1.0, abs(reference))
            for reference in supported_values)
        for value in numbers
    )
    return {
        "n_numbers": float(len(numbers)),
        "n_supported": float(supported),
        "unsupported_rate": 1.0 - supported / len(numbers),
    }


def action_consistency(
    user_msg: str, recorded_choice: str, candidates: Sequence[str]
) -> float:
    """Does the turn commit to the asset that was actually recorded?

    Accepts company names as well as symbols: the dialogue is written the way
    people speak, so a symbol-only check would score every correct turn zero.
    """
    from ..common.tickers import resolve_asset

    chosen = resolve_asset(user_msg or "", candidates)
    if chosen is None:
        return 0.0
    return 1.0 if chosen == (recorded_choice or "").upper() else 0.0


def profile_faithfulness(text: str, profile_terms: Sequence[str]) -> float:
    if not profile_terms:
        return 1.0
    lowered = (text or "").lower()
    hits = sum(int(str(term).lower() in lowered) for term in profile_terms)
    return hits / len(profile_terms)


def score_conversation(conversation, snapshots) -> Dict[str, float]:
    """Aggregate the per-turn checks over one canonical conversation."""
    leaks = 0
    unsupported: List[float] = []
    consistency: List[float] = []

    for step in conversation.steps:
        snapshot = snapshots.get(step.step, step.market_snapshot)
        texts = [
            step.advisor_panel.utility_advisor.msg,
            step.advisor_panel.momentum_advisor.msg,
            step.advisor_panel.safety_advisor.msg,
            step.user_turn.msg,
        ]
        for text in texts:
            leaks += len(leakage_scan(text))
            unsupported.append(market_factuality(text, snapshot)["unsupported_rate"])
        consistency.append(
            action_consistency(step.user_turn.msg, step.user_turn.choice,
                               list(step.market_snapshot)))

    n = max(1, len(conversation.steps))
    return {
        "leakage_hits": float(leaks),
        "leakage_per_step": leaks / n,
        "unsupported_rate": float(sum(unsupported) / max(1, len(unsupported))),
        "action_consistency": float(sum(consistency) / max(1, len(consistency))),
        "n_steps": float(len(conversation.steps)),
    }
