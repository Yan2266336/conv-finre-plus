"""Utility feature families (spec §5.13)."""
from __future__ import annotations

from typing import Dict, List, NamedTuple

import numpy as np

from .market import cross_sectional_zscore
from .schemas import SnapshotEntry

UTILITY_MODEL_NAMES = ("primary", "vol", "cvar_semivar")


class UtilityFeatures(NamedTuple):
    """gain rewarded, risk_a penalised by lambda, risk_b penalised by gamma."""

    gain: np.ndarray
    risk_a: np.ndarray
    risk_b: np.ndarray


def _daily_returns(entry: SnapshotEntry) -> np.ndarray:
    prices = np.asarray(entry.price_trend, dtype=float)
    if prices.size < 2:
        return np.array([0.0])
    return np.diff(prices) / prices[:-1]


def _semivariance(entry: SnapshotEntry) -> float:
    rets = _daily_returns(entry)
    downside = rets[rets < 0.0]
    if downside.size == 0:
        return 0.0
    return float(np.mean(downside**2))


def _worst_day_loss(entry: SnapshotEntry) -> float:
    """Single-window CVaR proxy: magnitude of the worst daily return."""
    rets = _daily_returns(entry)
    return float(max(0.0, -np.min(rets)))


def extract_features(
    snapshot: Dict[str, SnapshotEntry],
    tickers: List[str],
    model: str = "primary",
    standardize: bool = True,
) -> UtilityFeatures:
    if model not in UTILITY_MODEL_NAMES:
        raise ValueError(
            f"unknown utility model {model!r}; expected one of {UTILITY_MODEL_NAMES}"
        )

    gain = np.array([snapshot[t].mu for t in tickers], dtype=float)
    if model == "primary":
        risk_a = np.array([snapshot[t].var for t in tickers], dtype=float)
        risk_b = np.array([snapshot[t].mdd for t in tickers], dtype=float)
    elif model == "vol":
        risk_a = np.array([snapshot[t].vol for t in tickers], dtype=float)
        risk_b = np.array([snapshot[t].mdd for t in tickers], dtype=float)
    else:  # cvar_semivar
        risk_a = np.array([_semivariance(snapshot[t]) for t in tickers], dtype=float)
        risk_b = np.array([_worst_day_loss(snapshot[t]) for t in tickers], dtype=float)

    if standardize:
        gain = cross_sectional_zscore(gain)
        risk_a = cross_sectional_zscore(risk_a)
        risk_b = cross_sectional_zscore(risk_b)
    return UtilityFeatures(gain=gain, risk_a=risk_a, risk_b=risk_b)


def utility_scores(feats: UtilityFeatures, lam: float, gam: float) -> np.ndarray:
    """U = gain - lambda * risk_a - gamma * risk_b."""
    return feats.gain - lam * feats.risk_a - gam * feats.risk_b
