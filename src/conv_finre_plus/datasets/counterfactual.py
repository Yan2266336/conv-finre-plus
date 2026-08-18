"""Counterfactual preference interventions (spec §5.9).

Each intervention moves exactly one risk-related questionnaire dimension while
holding market data, candidates, and every other profile field fixed, so a
directional shift in the recommendation is attributable to that dimension.
"""
from __future__ import annotations

from typing import Dict, Tuple

from ..common.questionnaire import RISK_ITEMS

_DELTA = 0.34   # roughly one ordinal step on a 4-level item

# name -> (risk item moved, signed shift applied to that item)
INTERVENTIONS: Dict[str, Tuple[str, float]] = {
    "vol_tol_up": ("risk_attitude", _DELTA),
    "vol_tol_down": ("risk_attitude", -_DELTA),
    # higher drawdown aversion means a *lower* crash_reaction score
    "dd_aversion_up": ("crash_reaction", -_DELTA),
    "dd_aversion_down": ("crash_reaction", _DELTA),
    "horizon_up": ("emergency_fund", _DELTA),
    "horizon_down": ("emergency_fund", -_DELTA),
}

# +1 = recommendation should shift toward more risk, -1 = toward less
_DIRECTIONS: Dict[str, int] = {
    "vol_tol_up": 1,
    "vol_tol_down": -1,
    "dd_aversion_up": -1,
    "dd_aversion_down": 1,
    "horizon_up": 1,
    "horizon_down": -1,
    "none": 0,
}


def expected_direction(name: str) -> int:
    if name not in _DIRECTIONS:
        raise ValueError(f"unknown intervention {name!r}")
    return _DIRECTIONS[name]


def apply_intervention(risk_scores: Dict[str, float], name: str) -> Dict[str, float]:
    if name == "none":
        return dict(risk_scores)
    if name not in INTERVENTIONS:
        raise ValueError(
            f"unknown intervention {name!r}; expected one of "
            f"{sorted(set(INTERVENTIONS) | {'none'})}"
        )
    item, delta = INTERVENTIONS[name]
    out = dict(risk_scores)
    out[item] = min(1.0, max(0.0, out.get(item, 0.5) + delta))
    return out


def intervened_questionnaire_score(
    risk_scores: Dict[str, float], name: str
) -> float:
    scores = apply_intervention(risk_scores, name)
    values = [scores[item] for item in RISK_ITEMS if item in scores]
    return sum(values) / len(values) if values else 0.5
