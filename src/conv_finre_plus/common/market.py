"""Market tape construction.

Reproduces the windowing used by the original notebook so that labels stay
comparable with already-published evaluation files: step t uses closes
[t-1 .. t+5] (7 days) and is dated at index t+6.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .schemas import SnapshotEntry


def max_drawdown(prices: Sequence[float]) -> float:
    """Largest peak-to-trough decline within the window, as a fraction."""
    arr = np.asarray(prices, dtype=float)
    if arr.size < 2:
        return 0.0
    running_max = np.maximum.accumulate(arr)
    return float(np.max((running_max - arr) / running_max))


def cross_sectional_zscore(x: np.ndarray) -> np.ndarray:
    """Standardise across assets. Constant input maps to all zeros."""
    arr = np.asarray(x, dtype=float)
    std = float(np.std(arr))
    if std < 1e-12:
        return arr - float(np.mean(arr))
    return (arr - float(np.mean(arr))) / std


@dataclass(frozen=True)
class MarketTape:
    tape_id: str
    tickers: List[str]
    dates: List[str]
    _snapshots: Dict[int, Dict[str, SnapshotEntry]] = field(repr=False)
    _step_dates: Dict[int, str] = field(repr=False)

    @property
    def n_steps(self) -> int:
        return len(self._snapshots)

    def snapshot(self, step: int) -> Dict[str, SnapshotEntry]:
        if step not in self._snapshots:
            raise KeyError(f"step {step} not in tape (1..{self.n_steps})")
        return self._snapshots[step]

    def date_of(self, step: int) -> str:
        if step not in self._step_dates:
            raise KeyError(f"step {step} not in tape (1..{self.n_steps})")
        return self._step_dates[step]


def _snapshot_from_prices(prices: Sequence[float]) -> SnapshotEntry:
    arr = np.asarray(prices, dtype=float)
    rets = np.diff(arr) / arr[:-1] if arr.size > 1 else np.array([0.0])
    return SnapshotEntry(
        mu=float(np.mean(rets)),
        var=float(np.var(rets)),
        mdd=max_drawdown(arr),
        ret_7d=float(arr[-1] / arr[0] - 1.0) if arr[0] else 0.0,
        vol=float(np.std(rets)),
        current_price=float(arr[-1]),
        price_trend=[float(p) for p in arr],
    )


def build_tape_from_raw_json(
    path: str | Path,
    window_days: int = 7,
    n_steps: int = 23,
) -> MarketTape:
    """Build a tape from the raw `*_DAILY_LAST30D` stock JSON."""
    raw_bytes = Path(path).read_bytes()
    raw = json.loads(raw_bytes)

    closes = {
        key.replace("_DAILY_LAST30D", ""): [e["close"] for e in series]
        for key, series in raw.items()
    }
    tickers = sorted(closes)
    first_key = next(iter(raw))
    dates = [e["date"] for e in raw[first_key]]

    snapshots: Dict[int, Dict[str, SnapshotEntry]] = {}
    step_dates: Dict[int, str] = {}
    for step in range(1, n_steps + 1):
        start = step - 1
        end = start + window_days - 1          # inclusive
        snapshots[step] = {
            tk: _snapshot_from_prices(closes[tk][start : end + 1]) for tk in tickers
        }
        step_dates[step] = dates[min(end + 1, len(dates) - 1)]

    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    return MarketTape(
        tape_id=f"sha256:{digest}",
        tickers=tickers,
        dates=dates,
        _snapshots=snapshots,
        _step_dates=step_dates,
    )
