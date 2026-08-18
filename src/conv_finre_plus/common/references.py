"""Five reference views used as evaluation targets (spec §3.4, §6.2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .schemas import SnapshotEntry
from .utility import extract_features, utility_scores


@dataclass(frozen=True)
class ReferenceViews:
    utility_rank: List[str]
    revealed_rank: List[str]
    momentum_rank: List[str]
    safety_rank: List[str]
    utility_scores_map: Dict[str, float]
    revealed_scores_map: Dict[str, float]
    u_best: float
    u_worst: float


def build_reference_views(
    snapshot: Dict[str, SnapshotEntry],
    tickers: List[str],
    lam_c: float,
    gam_c: float,
    lam_f: float,
    gam_f: float,
    utility_model: str = "primary",
) -> ReferenceViews:
    feats = extract_features(snapshot, tickers, model=utility_model, standardize=True)

    util = {t: float(v) for t, v in zip(tickers, utility_scores(feats, lam_c, gam_c))}
    revealed = {t: float(v) for t, v in zip(tickers, utility_scores(feats, lam_f, gam_f))}
    risk = {
        t: float(lam_c * a + gam_c * b)
        for t, a, b in zip(tickers, feats.risk_a, feats.risk_b)
    }
    momentum = {t: snapshot[t].mu for t in tickers}

    return ReferenceViews(
        utility_rank=sorted(tickers, key=lambda t: util[t], reverse=True),
        revealed_rank=sorted(tickers, key=lambda t: revealed[t], reverse=True),
        momentum_rank=sorted(tickers, key=lambda t: momentum[t], reverse=True),
        safety_rank=sorted(tickers, key=lambda t: risk[t]),
        utility_scores_map=util,
        revealed_scores_map=revealed,
        u_best=max(revealed.values()),
        u_worst=min(revealed.values()),
    )
