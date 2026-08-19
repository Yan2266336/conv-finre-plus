"""Blind annotation packets and inter-rater analysis (spec §4.5, §7.7)."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

RATING_DIMENSIONS = (
    "profile_faithfulness", "market_factuality", "action_consistency",
    "risk_preference_consistency", "cross_turn_coherence", "role_consistency",
    "linguistic_naturalness", "unsupported_information", "hidden_label_leakage",
)


def build_blind_packet(
    pairs: Sequence[Dict[str, Any]], n_samples: int = 60, seed: int = 0
) -> pd.DataFrame:
    """One row per conversation, arm hidden and order shuffled.

    The arm mapping goes to ``result.attrs['key']`` so raters never see it.
    """
    rng = np.random.default_rng(seed)
    chosen = list(pairs)[: max(0, n_samples)]

    rows: List[Dict[str, Any]] = []
    key: List[Dict[str, Any]] = []
    for index, pair in enumerate(chosen):
        for arm, field in (("single_agent", "single_agent_text"),
                           ("multi_agent", "multi_agent_text")):
            blind_id = f"B{index:04d}{'A' if arm == 'single_agent' else 'B'}"
            rows.append({
                "blind_id": blind_id,
                "conversation_id": pair["conversation_id"],
                "user_id": pair.get("user_id", ""),
                "step": pair.get("step", 0),
                "text": pair[field],
            })
            key.append({"blind_id": blind_id,
                        "conversation_id": pair["conversation_id"], "arm": arm})

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    frame.attrs["key"] = pd.DataFrame(key)
    return frame


def write_packet(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=[c for c in ("arm",) if c in frame.columns]).to_csv(
        path, index=False)
    frame.attrs["key"].to_csv(path.with_name(path.stem + "_key.csv"), index=False)


def krippendorff_alpha(ratings: np.ndarray) -> float:
    """Interval-scale alpha. Rows are items, columns are raters; NaN allowed."""
    matrix = np.asarray(ratings, dtype=float)

    observed_pairs: List[float] = []
    for row in matrix:
        values = row[~np.isnan(row)]
        if values.size < 2:
            continue
        observed_pairs.extend((a - b) ** 2 for a, b in combinations(values, 2))
    if not observed_pairs:
        return float("nan")

    flat = matrix[~np.isnan(matrix)]
    expected_pairs = [(a - b) ** 2 for a, b in combinations(flat, 2)]
    if not expected_pairs:
        return float("nan")

    do = float(np.mean(observed_pairs))
    de = float(np.mean(expected_pairs))
    return 1.0 - do / de if de > 0 else 1.0


def icc_two_way(ratings: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single rater."""
    matrix = np.asarray(ratings, dtype=float)
    n, k = matrix.shape
    if n < 2 or k < 2:
        return float("nan")

    grand = np.nanmean(matrix)
    row_means = np.nanmean(matrix, axis=1)
    col_means = np.nanmean(matrix, axis=0)

    ms_rows = k * np.nansum((row_means - grand) ** 2) / (n - 1)
    ms_cols = n * np.nansum((col_means - grand) ** 2) / (k - 1)
    residual = matrix - row_means[:, None] - col_means[None, :] + grand
    ms_error = np.nansum(residual ** 2) / ((n - 1) * (k - 1))

    denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    if abs(denominator) < 1e-12:
        return float("nan")
    return float((ms_rows - ms_error) / denominator)


def analyse_returned_annotations(frame: pd.DataFrame) -> Dict[str, Any]:
    """Per-dimension agreement plus the paired single-vs-multi comparison."""
    from .stats import paired_permutation_test

    out: Dict[str, Any] = {}
    for dimension, block in frame.groupby("dimension"):
        wide = block.pivot_table(index="blind_id", columns="rater", values="score")
        matrix = wide.to_numpy(dtype=float)

        per_item = block.groupby(
            ["blind_id", "arm", "user_id"])["score"].mean().reset_index()
        single = per_item[per_item["arm"] == "single_agent"].sort_values("user_id")
        multi = per_item[per_item["arm"] == "multi_agent"].sort_values("user_id")

        length = min(len(single), len(multi))
        if length >= 2:
            diff, p = paired_permutation_test(
                single["score"].to_numpy()[:length],
                multi["score"].to_numpy()[:length],
                single["user_id"].to_numpy()[:length],
                n_perm=5000, seed=0,
            )
        else:
            diff, p = float("nan"), float("nan")

        out[str(dimension)] = {
            "krippendorff_alpha": krippendorff_alpha(matrix),
            "icc": icc_two_way(matrix),
            "mean_single_agent": float(single["score"].mean()) if len(single) else float("nan"),
            "mean_multi_agent": float(multi["score"].mean()) if len(multi) else float("nan"),
            "mean_diff": diff,
            "p_value": p,
            "n_items": float(len(wide)),
            "n_raters": float(wide.shape[1]),
        }
    return out
