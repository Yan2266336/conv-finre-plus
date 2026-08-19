"""Closed-loop portfolio consequences (spec §5.14).

A ranking is not an allocation policy, so the mapping is fixed in advance and
applied identically to every model and user. Results are a controlled
consequence study, not evidence of deployable investment performance.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

_RANK_WEIGHTS = (0.5, 0.3, 0.2)


def _top1(ranking: Sequence[str], candidates: Sequence[str]) -> Dict[str, float]:
    return {ranking[0]: 1.0} if ranking else {}


def _rank_weighted(
    ranking: Sequence[str], candidates: Sequence[str]
) -> Dict[str, float]:
    chosen = list(ranking)[: len(_RANK_WEIGHTS)]
    if not chosen:
        return {}
    weights = _RANK_WEIGHTS[: len(chosen)]
    total = sum(weights)
    return {t: w / total for t, w in zip(chosen, weights)}


ALLOCATION_POLICIES: Dict[
    str, Callable[[Sequence[str], Sequence[str]], Dict[str, float]]
] = {"top1": _top1, "rank_weighted": _rank_weighted}


def _max_drawdown(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    if array.size < 2:
        return 0.0
    running_max = np.maximum.accumulate(array)
    return float(np.max((running_max - array) / running_max))


def simulate_policy(
    ranks_by_step: Dict[int, List[str]],
    returns_by_step: Dict[int, Dict[str, float]],
    policy: str = "top1",
) -> Dict[str, float]:
    if policy not in ALLOCATION_POLICIES:
        raise ValueError(
            f"unknown policy {policy!r}; expected one of {sorted(ALLOCATION_POLICIES)}")
    allocate = ALLOCATION_POLICIES[policy]

    steps = sorted(set(ranks_by_step) & set(returns_by_step))
    equity = [1.0]
    step_returns: List[float] = []
    turnovers: List[float] = []
    previous: Dict[str, float] = {}

    for step in steps:
        returns = returns_by_step[step]
        weights = allocate(ranks_by_step[step], list(returns))
        realized = sum(w * returns.get(t, 0.0) for t, w in weights.items())
        step_returns.append(realized)
        equity.append(equity[-1] * (1.0 + realized))

        tickers = set(weights) | set(previous)
        turnovers.append(
            0.5 * sum(abs(weights.get(t, 0.0) - previous.get(t, 0.0)) for t in tickers))
        previous = weights

    return {
        "cumulative_return": float(equity[-1] - 1.0),
        "volatility": float(np.std(step_returns, ddof=1)) if len(step_returns) > 1 else 0.0,
        "max_drawdown": _max_drawdown(equity),
        "turnover": float(np.mean(turnovers[1:])) if len(turnovers) > 1 else 0.0,
        "n_steps": float(len(steps)),
    }


def cumulative_decision_utility(
    ranks_by_step: Dict[int, List[str]],
    scores_by_step: Dict[int, Dict[str, float]],
    policy: str = "top1",
) -> float:
    if policy not in ALLOCATION_POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    allocate = ALLOCATION_POLICIES[policy]
    total = 0.0
    for step in sorted(set(ranks_by_step) & set(scores_by_step)):
        scores = scores_by_step[step]
        weights = allocate(ranks_by_step[step], list(scores))
        total += sum(w * scores.get(t, 0.0) for t, w in weights.items())
    return float(total)
