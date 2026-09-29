"""Uncertainty estimation with the user as the unit of resampling (spec §5.15).

Longitudinal records are nested inside participants. Treating each decision
step as independent would understate uncertainty, so every routine here
resamples or permutes whole clusters.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd


def _as_arrays(values: Sequence[float], clusters: Sequence[Any]):
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    if v.shape[0] != c.shape[0]:
        raise ValueError("values and clusters must have the same length")
    if v.size == 0:
        raise ValueError("values must not be empty")
    return v, c


def clustered_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[Any],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    v, c = _as_arrays(values, clusters)
    unique = np.unique(c)
    index_by_cluster = {u: np.flatnonzero(c == u) for u in unique}

    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        drawn = rng.choice(unique, size=unique.size, replace=True)
        picked = np.concatenate([index_by_cluster[u] for u in drawn])
        means[b] = v[picked].mean()

    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[Any],
    n_perm: int = 10000,
    seed: int = 0,
    plus_one: bool = False,
) -> Tuple[float, float]:
    """Two-sided sign-flip test. Whole clusters flip together, which is what
    makes the test valid for repeated measures on the same participant.

    plus_one=True gives (b+1)/(n_perm+1), which is never exactly 0; the
    default stays b/n_perm so earlier results are reproduced unchanged."""
    va, c = _as_arrays(a, clusters)
    vb, _ = _as_arrays(b, clusters)
    diff = va - vb

    unique = np.unique(c)
    per_cluster = np.array([diff[c == u].mean() for u in unique])
    observed = float(per_cluster.mean())

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, unique.size))
    null = (signs * per_cluster).mean(axis=1)
    extreme = int((np.abs(null) >= abs(observed) - 1e-12).sum())
    p = (extreme + 1) / (n_perm + 1) if plus_one else extreme / n_perm
    return observed, float(p)


def benjamini_hochberg(
    pvalues: Sequence[float], alpha: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]

    qs = ranked * n / (np.arange(n) + 1)
    qs = np.minimum.accumulate(qs[::-1])[::-1]
    qs = np.clip(qs, 0.0, 1.0)

    qvalues = np.empty(n, dtype=float)
    qvalues[order] = qs
    return qvalues <= alpha, qvalues


def rank_agreement(
    a_scores: Dict[str, float], b_scores: Dict[str, float]
) -> Dict[str, float]:
    from scipy.stats import kendalltau, spearmanr

    shared = sorted(set(a_scores) & set(b_scores))
    if len(shared) < 2:
        raise ValueError("rank_agreement needs at least 2 shared models")
    x = [a_scores[m] for m in shared]
    y = [b_scores[m] for m in shared]

    tau = kendalltau(x, y).correlation
    rho = spearmanr(x, y).correlation
    return {
        "kendall_tau": float(tau) if tau == tau else 0.0,
        "spearman_rho": float(rho) if rho == rho else 0.0,
        "n_models": float(len(shared)),
    }


def rank_agreement_ci(
    a_by_user: Dict[Any, Dict[str, float]],
    b_by_user: Dict[Any, Dict[str, float]],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Tuple[float, float, float]]:
    """Bootstrap users, recompute each side's model ranking, compare."""
    users = sorted(set(a_by_user) & set(b_by_user))
    if len(users) < 2:
        raise ValueError("rank_agreement_ci needs at least 2 shared users")

    def aggregate(by_user, chosen):
        totals: Dict[str, list] = {}
        for u in chosen:
            for model, value in by_user[u].items():
                totals.setdefault(model, []).append(value)
        return {m: float(np.mean(v)) for m, v in totals.items()}

    point = rank_agreement(aggregate(a_by_user, users), aggregate(b_by_user, users))

    rng = np.random.default_rng(seed)
    draws: Dict[str, list] = {"kendall_tau": [], "spearman_rho": []}
    for _ in range(n_boot):
        chosen = list(rng.choice(users, size=len(users), replace=True))
        try:
            sample = rank_agreement(
                aggregate(a_by_user, chosen), aggregate(b_by_user, chosen))
        except ValueError:
            continue
        for key in draws:
            draws[key].append(sample[key])

    out: Dict[str, Tuple[float, float, float]] = {}
    for key, values in draws.items():
        array = np.asarray(values, dtype=float)
        lo, hi = (np.quantile(array, [alpha / 2, 1 - alpha / 2])
                  if array.size else (point[key], point[key]))
        out[key] = (point[key], float(lo), float(hi))
    return out


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    nx, ny = x.size, y.size
    if nx < 2 or ny < 2:
        return 0.0
    pooled = ((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2)
    if pooled < 1e-24:
        return 0.0
    return float((x.mean() - y.mean()) / np.sqrt(pooled))


def mixed_effects_or_fallback(
    frame: pd.DataFrame, formula: str, group_col: str
) -> Dict[str, Any]:
    """Mixed-effects model if statsmodels is installed, clustered bootstrap if not.

    statsmodels is an optional dependency: the analysis must still run without it,
    but it must say so rather than silently reporting a different estimator.
    """
    response = formula.split("~")[0].strip()
    try:
        import statsmodels.formula.api as smf
    except ImportError as exc:
        mean, lo, hi = clustered_bootstrap_ci(
            frame[response].to_numpy(), frame[group_col].to_numpy())
        return {
            "fallback": True,
            "reason": f"statsmodels not installed ({exc}); "
                      f"reporting a user-clustered bootstrap CI instead",
            "clustered_ci": {"mean": mean, "lo": lo, "hi": hi},
        }

    model = smf.mixedlm(formula, frame, groups=frame[group_col]).fit()
    return {
        "fallback": False,
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "summary": str(model.summary()),
    }
