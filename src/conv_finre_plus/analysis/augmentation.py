"""Synthetic augmentation and evaluation sample efficiency (spec §5.11)."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from .stats import rank_agreement


def model_scores_by_user(
    scored_frame: pd.DataFrame, metric: str = "uNDCG"
) -> Dict[str, Dict[str, float]]:
    grouped = scored_frame.groupby(["user_id", "model"])[metric].mean()
    out: Dict[str, Dict[str, float]] = {}
    for (user, model), value in grouped.items():
        out.setdefault(str(user), {})[str(model)] = float(value)
    return out


def ranking_from_users(
    by_user: Dict[str, Dict[str, float]], users: Sequence[str]
) -> Dict[str, float]:
    totals: Dict[str, List[float]] = {}
    for user in users:
        for model, value in by_user.get(user, {}).items():
            totals.setdefault(model, []).append(value)
    return {m: float(np.mean(v)) for m, v in totals.items()}


def augmentation_gain(
    human_by_user: Dict[str, Dict[str, float]],
    synth_by_user: Dict[str, Dict[str, float]],
    h_values: Sequence[int],
    n_synth: int,
    n_repeats: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Gain(h, s, z) from spec equation (6).

    Positive gain means synthetic users move the evaluation closer to the
    ranking obtained from the full human cohort; negative means they add bias.
    """
    human_users = sorted(human_by_user)
    synth_users = sorted(synth_by_user)
    reference = ranking_from_users(human_by_user, human_users)

    rows: List[Dict[str, Any]] = []
    for h in h_values:
        if h > len(human_users):
            raise ValueError(
                f"h={h} exceeds the {len(human_users)} available human users")

        rng = np.random.default_rng(seed + h)
        gains, human_taus, augmented_taus = [], [], []
        for _ in range(n_repeats):
            subset = list(rng.choice(human_users, size=h, replace=False))
            human_only = ranking_from_users(human_by_user, subset)

            drawn = list(rng.choice(
                synth_users, size=min(n_synth, len(synth_users)), replace=False))
            synth_ranking = ranking_from_users(synth_by_user, drawn)

            merged: Dict[str, List[float]] = {}
            for model, value in human_only.items():
                merged.setdefault(model, []).append(value * h)
            for model, value in synth_ranking.items():
                merged.setdefault(model, []).append(value * len(drawn))
            denominator = h + len(drawn)
            augmented = {m: sum(v) / denominator for m, v in merged.items()}

            try:
                tau_human = rank_agreement(human_only, reference)["kendall_tau"]
                tau_aug = rank_agreement(augmented, reference)["kendall_tau"]
            except ValueError:
                continue
            human_taus.append(tau_human)
            augmented_taus.append(tau_aug)
            gains.append(tau_aug - tau_human)

        array = np.asarray(gains, dtype=float)
        lo, hi = (np.quantile(array, [alpha / 2, 1 - alpha / 2])
                  if array.size else (float("nan"), float("nan")))
        rows.append({
            "h": h,
            "n_synth": min(n_synth, len(synth_users)),
            "mean_gain": float(array.mean()) if array.size else float("nan"),
            "lo": float(lo),
            "hi": float(hi),
            "tau_human_only": float(np.mean(human_taus)) if human_taus else float("nan"),
            "tau_augmented": float(np.mean(augmented_taus)) if augmented_taus else float("nan"),
            "n_repeats": float(array.size),
        })
    return pd.DataFrame(rows)
