"""The market the participants actually saw (spec §2.1).

The platform loaded an intraday dataset and took each day's last bar as that
day's price; every recorded human return reproduces from it, which the daily
file used elsewhere in the benchmark does not.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

START_DAY = 7
N_DAYS = 30
N_STEPS = N_DAYS - START_DAY


@dataclass(frozen=True)
class PlatformMarket:
    assets: List[str]
    dates: List[str]
    bars: Dict[str, List[List[float]]]

    def close(self, asset: str, day_index: int) -> float:
        return float(self.bars[asset][day_index][-1])


def load_platform_market(path: str | Path) -> PlatformMarket:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assets = list(raw)
    dates = [row["date"] for row in raw[assets[0]]]
    if len(dates) != N_DAYS:
        raise ValueError(f"expected {N_DAYS} days, found {len(dates)}")
    bars: Dict[str, List[List[float]]] = {}
    for asset in assets:
        rows = raw[asset]
        if [row["date"] for row in rows] != dates:
            raise ValueError(f"{asset}: dates differ from {assets[0]}")
        bars[asset] = [[float(x) for x in row["close"]] for row in rows]
    return PlatformMarket(assets=assets, dates=dates, bars=bars)
