"""The stock-selection platform as a state machine (spec §2).

Mirrors App_Old.tsx of the AssetChoice Space: tickers are shown as
"Ticker k", the daily chart is normalised to the first day, the intraday view
covers one visible day, a confirmed pick reveals its next-day return, and
"Reset (keep data)" clears the picks. Nothing here does I/O.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .platform_data import N_DAYS, N_STEPS, START_DAY, PlatformMarket

_LABEL = re.compile(r"\s*(?:ticker\s*)?(\d+)\s*", re.IGNORECASE)


class EnvError(Exception):
    """A request the platform would not accept; the state is unchanged."""


def ticker_label(index: int) -> str:
    return f"Ticker {index + 1}"


class MarketEnv:
    def __init__(self, market: PlatformMarket,
                 state: Optional[Dict[str, Any]] = None) -> None:
        self.market = market
        state = state or {}
        self.picks: List[Dict[str, Any]] = [dict(p) for p in state.get("picks", [])]
        self.resets: int = int(state.get("resets", 0))

    # -- identity ----------------------------------------------------------
    def label(self, asset: str) -> str:
        return ticker_label(self.market.assets.index(asset))

    def asset_for(self, text: str) -> str:
        match = _LABEL.fullmatch(text or "")
        if not match:
            raise EnvError(
                f"unknown ticker {text!r}; use a label such as 'Ticker 3'")
        k = int(match.group(1))
        n = len(self.market.assets)
        if not 1 <= k <= n:
            raise EnvError(f"there is no Ticker {k}; choose Ticker 1 to Ticker {n}")
        return self.market.assets[k - 1]

    # -- progress ----------------------------------------------------------
    @property
    def window_len(self) -> int:
        return START_DAY + len(self.picks)

    @property
    def finished(self) -> bool:
        return len(self.picks) >= N_STEPS

    def status(self) -> str:
        if self.finished:
            return (f"The exercise is complete: Day {N_DAYS}/{N_DAYS}, "
                    f"{N_STEPS} of {N_STEPS} selections made.")
        made = len(self.picks)
        return (f"Day {self.window_len}/{N_DAYS}. Selections made: {made} of "
                f"{N_STEPS}. Remaining: {N_STEPS - made}.")

    # -- views -------------------------------------------------------------
    def _columns(self, ticker: Optional[str]) -> List[str]:
        return [self.asset_for(ticker)] if ticker else list(self.market.assets)

    def chart(self, ticker: Optional[str] = None) -> str:
        assets = self._columns(ticker)
        w = self.window_len
        head = ["Day", "Date      "] + [self.label(a) for a in assets]
        lines = [f"Daily view: closing values normalized to Day 1 = 1.0000. "
                 f"Showing Day 1 to Day {w} of {N_DAYS}.",
                 "  ".join(head)]
        for d in range(w):
            values = [self.market.close(a, d) / self.market.close(a, 0) for a in assets]
            lines.append("  ".join(
                [f"{d + 1:<3}", self.market.dates[d]] + [f"{v:8.4f}" for v in values]))
        return "\n".join(lines)

    def intraday(self, day: Optional[int] = None, ticker: Optional[str] = None) -> str:
        w = self.window_len
        day = w if day is None else int(day)
        if not 1 <= day <= w:
            raise EnvError(f"Day {day} is not visible yet; choose a day from 1 to {w}")
        assets = self._columns(ticker)
        series = {a: self.market.bars[a][day - 1] for a in assets}
        n_bars = max(len(s) for s in series.values())
        lines = [f"Intraday view for Day {day} ({self.market.dates[day - 1]}): "
                 f"5-minute bars normalized to the first bar of the day = 1.0000.",
                 "  ".join(["Bar"] + [self.label(a) for a in assets])]
        for i in range(n_bars):
            cells = []
            for a in assets:
                s = series[a]
                cells.append(f"{s[i] / s[0]:8.4f}" if i < len(s) else "       -")
            lines.append("  ".join([f"{i + 1:<3}"] + cells))
        return "\n".join(lines)

    def portfolio(self) -> str:
        if not self.picks:
            return "Portfolio value starts at 1.0000. No selections yet."
        value = 1.0
        lines = ["Portfolio value starts at 1.0000.",
                 "Step  Date        Ticker     Next-day return  Portfolio value"]
        for p in self.picks:
            value *= 1.0 + p["ret"]
            lines.append(f"{p['step']:<5} {p['date']}  {self.label(p['asset']):<9}  "
                         f"{p['ret'] * 100:>8.2f}%        {value:.4f}")
        lines.append(f"Cumulative return: {(value - 1) * 100:.2f}% over "
                     f"{len(self.picks)} selections.")
        return "\n".join(lines)

    # -- actions -----------------------------------------------------------
    def pick(self, ticker: str, reason: str) -> str:
        if self.finished:
            raise EnvError("the exercise is already complete")
        asset = self.asset_for(ticker)
        if not reason or not reason.strip():
            raise EnvError("give a one-sentence reason with --reason")
        t = self.window_len - 1
        ret = self.market.close(asset, t + 1) / self.market.close(asset, t) - 1.0
        step = len(self.picks) + 1
        self.picks.append({"step": step, "date": self.market.dates[t + 1],
                           "asset": asset, "ret": ret, "reason": reason.strip()})
        message = (f"Pick {step}: {self.label(asset)} → next-day return "
                   f"{ret * 100:.2f}%. Now showing Day {self.window_len}/{N_DAYS}.")
        if self.finished:
            message += " The exercise is complete."
        return message

    def reset(self) -> str:
        self.picks = []
        self.resets += 1
        return f"Selections cleared. Back to Day {START_DAY}/{N_DAYS}."

    # -- persistence -------------------------------------------------------
    def to_state(self) -> Dict[str, Any]:
        return {"picks": [dict(p) for p in self.picks], "resets": self.resets}

    def trajectory(self) -> Dict[str, Any]:
        """Same shape as the platform's run_summary, plus reasons and resets."""
        value, portfolio = 1.0, []
        for p in self.picks:
            value *= 1.0 + p["ret"]
            portfolio.append({"step": p["step"], "date": p["date"], "value": value})
        return {
            "meta": {"start_day": START_DAY, "max_days": N_DAYS, "max_steps": N_STEPS,
                     "dataset_name": "multi_intradays_20251021"},
            "assets": list(self.market.assets),
            "dates": list(self.market.dates),
            "selections": [dict(p) for p in self.picks],
            "portfolio": portfolio,
            "resets": self.resets,
        }
