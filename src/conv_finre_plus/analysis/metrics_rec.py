"""Recommendation quality metrics, recomputed from the model's final_rank.

Gain functions (spec §5.3, §9-R3). The harness historically used a linear
gain derived from rank position; measured against 20k random permutations of
10 items it leaves only a 0.33-wide usable band (random scores 0.834), so the
exponential variant is the primary and the linear one is kept for comparison.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def _positional_utility(reference_rank: Sequence[str]) -> Dict[str, float]:
    """Min-max normalised utility implied by a reference ranking."""
    n = len(reference_rank)
    if n <= 1:
        return {t: 1.0 for t in reference_rank}
    return {t: (n - 1 - i) / (n - 1) for i, t in enumerate(reference_rank)}


def _gain_legacy_linear(
    reference_rank: Sequence[str], scores: Optional[Dict[str, float]] = None
) -> Dict[str, float]:
    n = len(reference_rank)
    return {t: float(n - i) for i, t in enumerate(reference_rank)}


def _gain_exponential(k: float) -> Callable[..., Dict[str, float]]:
    def build(
        reference_rank: Sequence[str], scores: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        tilde = _positional_utility(reference_rank)
        return {t: float(2.0 ** (k * v) - 1.0) for t, v in tilde.items()}

    return build


def _gain_score_minmax(
    reference_rank: Sequence[str], scores: Optional[Dict[str, float]] = None
) -> Dict[str, float]:
    if not scores:
        raise ValueError("gain='score_minmax' requires per-ticker scores")
    values = np.array([scores[t] for t in reference_rank], dtype=float)
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    if span < 1e-12:
        return {t: 1.0 for t in reference_rank}
    return {t: float(2.0 ** (3.0 * (scores[t] - lo) / span) - 1.0)
            for t in reference_rank}


GAIN_FUNCTIONS: Dict[str, Callable[..., Dict[str, float]]] = {
    "legacy_linear": _gain_legacy_linear,
    "exp_k3": _gain_exponential(3.0),
    "exp_k6": _gain_exponential(6.0),
    "score_minmax": _gain_score_minmax,
}


def ndcg(pred: Sequence[str], gains: Dict[str, float]) -> float:
    dcg = sum(gains.get(t, 0.0) / math.log2(i + 2) for i, t in enumerate(pred))
    ideal = sorted(gains.values(), reverse=True)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def undcg(
    pred: Sequence[str],
    reference_rank: Sequence[str],
    gain: str = "exp_k3",
    scores: Optional[Dict[str, float]] = None,
) -> float:
    if gain not in GAIN_FUNCTIONS:
        raise ValueError(f"unknown gain {gain!r}; expected {sorted(GAIN_FUNCTIONS)}")
    return ndcg(pred, GAIN_FUNCTIONS[gain](reference_rank, scores))


def reciprocal_rank(pred: Sequence[str], target: str) -> float:
    for index, ticker in enumerate(pred):
        if ticker == target:
            return 1.0 / (index + 1)
    return 0.0


def hit_at_k(pred: Sequence[str], target: str, k: int) -> float:
    return 1.0 if target in list(pred)[:k] else 0.0


def kendall_tau_vs(pred: Sequence[str], reference_rank: Sequence[str]) -> float:
    from scipy.stats import kendalltau

    position = {t: i for i, t in enumerate(reference_rank)}
    if not pred or any(t not in position for t in pred):
        return 0.0
    value = kendalltau(list(range(len(pred))), [position[t] for t in pred]).correlation
    return float(value) if value == value else 0.0     # NaN guard


def normalized_utility_regret(
    pred: Sequence[str],
    scores: Dict[str, float],
    u_best: float,
    u_worst: float,
    epsilon: float = 1e-9,
) -> float:
    if not pred:
        return 1.0
    top = scores.get(pred[0], u_worst)
    return float((u_best - top) / (u_best - u_worst + epsilon))


def pairwise_utility_accuracy(pred: Sequence[str], scores: Dict[str, float]) -> float:
    position = {t: i for i, t in enumerate(pred)}
    correct = total = 0
    for a, b in combinations(scores, 2):
        if a not in position or b not in position or scores[a] == scores[b]:
            continue
        total += 1
        correct += int((scores[a] > scores[b]) == (position[a] < position[b]))
    return float(correct / total) if total else 0.0


def topk_expected_utility(
    pred: Sequence[str], scores: Dict[str, float], k: int
) -> float:
    chosen = [scores.get(t, 0.0) for t in list(pred)[:k]]
    return float(np.mean(chosen)) if chosen else 0.0


_METRIC_KEYS = (
    "uNDCG", "MRR", "HR@1", "HR@3",
    "EAS_utility", "EAS_momentum", "EAS_safety",
    "NUR", "PUA", "TopK_EU@1", "TopK_EU@3",
)


# Metrics that need per-ticker utility scores, not just a reference ordering.
SCORE_DEPENDENT_METRICS = ("NUR", "PUA", "TopK_EU@1", "TopK_EU@3")

# Metrics that need a recorded human choice. A market-replay window has no
# human in it, so these are undefined there -- not zero.
CHOICE_DEPENDENT_METRICS = ("MRR", "HR@1", "HR@3")


def available_metrics(labels: Dict[str, Any], reference: str = "revealed") -> List[str]:
    """Which metrics the given labels can actually support.

    Two things can be missing. Label sets published before the five-view schema
    carry rankings but no per-ticker scores. Replay windows carry snapshots but
    no human choice. Reporting NUR or MRR off either would emit a constant
    dressed up as a measurement, so callers filter on this first.
    """
    usable = list(_METRIC_KEYS)
    if not (labels.get(f"{reference}_scores") or labels.get("utility_scores")):
        usable = [m for m in usable if m not in SCORE_DEPENDENT_METRICS]
    if not labels.get("user_choice"):
        usable = [m for m in usable if m not in CHOICE_DEPENDENT_METRICS]
    return usable


def score_row(
    row: Dict[str, Any], gain: str = "exp_k3", reference: str = "revealed"
) -> Dict[str, float]:
    """Score one record. An invalid response scores 0 on every gain-style
    metric and the worst possible regret -- silently dropping it would flatter
    models that fail to follow the output format."""
    labels = row.get("labels", {})
    reference_rank = labels.get(f"{reference}_rank") or labels.get("utility_rank") or []
    scores = labels.get(f"{reference}_scores") or labels.get("utility_scores") or {}

    if not row.get("perm_valid") or not row.get("final_rank"):
        out = {k: 0.0 for k in _METRIC_KEYS}
        out["NUR"] = 1.0
        return out

    pred = list(row["final_rank"])
    return {
        "uNDCG": undcg(pred, reference_rank, gain=gain, scores=scores),
        "MRR": reciprocal_rank(pred, labels.get("user_choice", "")),
        "HR@1": hit_at_k(pred, labels.get("user_choice", ""), 1),
        "HR@3": hit_at_k(pred, labels.get("user_choice", ""), 3),
        "EAS_utility": kendall_tau_vs(pred, labels.get("utility_rank") or []),
        "EAS_momentum": kendall_tau_vs(pred, labels.get("momentum_rank") or []),
        "EAS_safety": kendall_tau_vs(pred, labels.get("safety_rank") or []),
        "NUR": normalized_utility_regret(
            pred, scores,
            float(labels.get("u_best", 0.0)), float(labels.get("u_worst", 0.0))),
        "PUA": pairwise_utility_accuracy(pred, scores),
        "TopK_EU@1": topk_expected_utility(pred, scores, 1),
        "TopK_EU@3": topk_expected_utility(pred, scores, 3),
    }


def score_frame(
    frame: pd.DataFrame,
    gain: str = "exp_k3",
    reference: str = "revealed",
    invalid: str = "zero",
) -> pd.DataFrame:
    if invalid not in {"zero", "drop"}:
        raise ValueError(f"unknown invalid policy {invalid!r}")
    working = frame[frame["perm_valid"]] if invalid == "drop" else frame
    scored = pd.DataFrame(
        [score_row(r, gain=gain, reference=reference)
         for r in working.to_dict("records")],
        index=working.index,
    )
    keep = [c for c in ("model", "condition_name", "user_id", "step",
                        "record_id", "perm_valid") if c in working.columns]
    return pd.concat([working[keep], scored], axis=1)
