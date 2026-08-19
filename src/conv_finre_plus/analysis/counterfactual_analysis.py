"""Analysis side of the counterfactual preference interventions (spec §5.9).

Phase 2 builds the paired datasets; this scores whether a model's
recommendation actually moves in the direction the intervention implies, with
market data and every other profile field held fixed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ..common.market import MarketTape
from ..common.schemas import SnapshotEntry
from ..common.utility import extract_features
from ..datasets.counterfactual import expected_direction


def topk_asset_profile(
    ranking: Sequence[str],
    snapshot: Dict[str, SnapshotEntry],
    tickers: Sequence[str],
    k: int = 3,
) -> Dict[str, float]:
    """Average characteristics of the top-k recommended assets.

    ``risk_score`` is the mean standardised risk (var + mdd) of the top-k, so
    it is comparable across steps whose raw scales differ.
    """
    chosen = [t for t in list(ranking)[:k] if t in snapshot]
    if not chosen:
        return {"mean_mu": float("nan"), "mean_var": float("nan"),
                "mean_vol": float("nan"), "mean_mdd": float("nan"),
                "risk_score": float("nan"), "n_assets": 0.0}

    feats = extract_features(snapshot, list(tickers), model="primary",
                             standardize=True)
    index = {t: i for i, t in enumerate(tickers)}
    risk = float(np.mean([
        feats.risk_a[index[t]] + feats.risk_b[index[t]] for t in chosen]))
    return {
        "mean_mu": float(np.mean([snapshot[t].mu for t in chosen])),
        "mean_var": float(np.mean([snapshot[t].var for t in chosen])),
        "mean_vol": float(np.mean([snapshot[t].vol for t in chosen])),
        "mean_mdd": float(np.mean([snapshot[t].mdd for t in chosen])),
        "risk_score": risk,
        "n_assets": float(len(chosen)),
    }


_FEATURES = ("mean_mu", "mean_var", "mean_vol", "mean_mdd")


def intervention_shift(
    base_frame: pd.DataFrame,
    intervened_frame: pd.DataFrame,
    tape: MarketTape,
    k: int = 3,
) -> pd.DataFrame:
    """Per (model, user, step) change in the top-k asset profile."""
    key = ["model", "user_id", "step"]
    base = base_frame.set_index(key)
    intervened = intervened_frame.set_index(key)

    rows: List[Dict[str, Any]] = []
    for identifier in base.index.intersection(intervened.index):
        left, right = base.loc[identifier], intervened.loc[identifier]
        if not (left.get("perm_valid") and right.get("perm_valid")):
            continue
        if left.get("final_rank") is None or right.get("final_rank") is None:
            continue

        snapshot = tape.snapshot(int(identifier[2]))
        before = topk_asset_profile(left["final_rank"], snapshot, tape.tickers, k)
        after = topk_asset_profile(right["final_rank"], snapshot, tape.tickers, k)

        row = {"model": identifier[0], "user_id": identifier[1],
               "step": int(identifier[2]),
               "risk_shift": after["risk_score"] - before["risk_score"]}
        for feature in _FEATURES:
            row[f"delta_{feature}"] = after[feature] - before[feature]
        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["model", "user_id", "step"]).reset_index(drop=True)


def directional_consistency(
    shifts: pd.DataFrame, intervention: str, tolerance: float = 1e-12
) -> pd.DataFrame:
    """Fraction of pairs where the recommendation moved as theory predicts.

    Ties (no movement at all) are excluded rather than counted as agreement:
    a model that ignores the intervention should not score 100%.
    """
    direction = expected_direction(intervention)

    rows: List[Dict[str, Any]] = []
    for model, block in shifts.groupby("model"):
        values = block["risk_shift"].to_numpy(dtype=float)
        moved = values[np.abs(values) > tolerance]
        consistent = int(np.sum(np.sign(moved) == direction))
        n_pairs = int(moved.size)
        rows.append({
            "model": model,
            "intervention": intervention,
            "expected_direction": direction,
            "n_pairs": n_pairs,
            "n_consistent": consistent,
            "consistency_rate": (consistent / n_pairs) if n_pairs else float("nan"),
            "p_value": (float(binomtest(consistent, n_pairs, 0.5).pvalue)
                        if n_pairs > 0 else float("nan")),
            "n_ties": int(values.size - moved.size),
        })
    return pd.DataFrame(rows)
