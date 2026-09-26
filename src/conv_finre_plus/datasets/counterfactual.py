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
    "profile": 0,
}


def expected_direction(name: str) -> int:
    if name not in _DIRECTIONS:
        raise ValueError(f"unknown intervention {name!r}")
    return _DIRECTIONS[name]


def apply_intervention(risk_scores: Dict[str, float], name: str) -> Dict[str, float]:
    if name in ("none", "profile"):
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


# How each item is shown to a model. Both ends are named, because a bare 0.67
# means nothing to a reader who does not know which way the scale runs.
_PROFILE_LINES = (
    ("risk_attitude", "Risk attitude",
     "0 = very risk averse, 1 = fairly cautious but willing to take some risk"),
    ("crash_reaction", "Reaction to a sudden 15% portfolio drop",
     "0 = would sell immediately, 1 = would see a buying opportunity"),
    ("emergency_fund", "Emergency cash cushion",
     "0 = under 1 month of expenses, 1 = over 12 months"),
    ("financial_literacy", "Financial literacy",
     "0 = no understanding, 1 = expert"),
    ("investment_experience", "Investment experience",
     "0 = none, 1 = over 10 years"),
)


def profile_block(risk_scores: Dict[str, float], name: str) -> str:
    """The questionnaire profile as the model reads it, after intervention `name`.

    The paired control is `"profile"`: the same block with the participant's
    real values. Comparing an intervention against it isolates the one edited
    line; comparing against a prompt with no block at all would also measure
    the effect of having a block.
    """
    scores = apply_intervention(risk_scores, name)
    lines = ["Investor questionnaire profile (each item on a 0-1 scale):"]
    for item, label, ends in _PROFILE_LINES:
        lines.append(f"- {label} ({ends}): {scores.get(item, 0.5):.2f}")
    return "\n".join(lines)


def applied_shift(risk_scores: Dict[str, float], name: str) -> Dict[str, object]:
    """What an intervention actually did to this participant.

    A participant already at the edge of a scale cannot be moved further, and
    the clipped record is not an intervention at all; it has to be reported as
    such rather than counted as a response of zero.
    """
    if name not in INTERVENTIONS:
        return {"item": None, "before": None, "after": None, "delta": 0.0,
                "noop": True}
    item, _ = INTERVENTIONS[name]
    before = float(risk_scores.get(item, 0.5))
    after = float(apply_intervention(risk_scores, name)[item])
    return {"item": item, "before": before, "after": after,
            "delta": after - before, "noop": abs(after - before) < 1e-12}
