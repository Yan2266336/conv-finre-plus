"""Multi-level simulator fidelity (spec Table 3).

No single statistic settles whether a synthetic user substitutes for a real
one, so each level answers a different question and they are reported together.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _distribution(choices: Sequence[str], support: Sequence[str]) -> np.ndarray:
    counts = Counter(choices)
    total = sum(counts.values()) or 1
    return np.array([counts.get(s, 0) / total for s in support], dtype=float)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Base-2 Jensen-Shannon divergence: 0 identical, 1 disjoint."""
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def outcome_fidelity(
    human_choices: Sequence[str], sim_choices: Sequence[str]
) -> Dict[str, float]:
    if len(human_choices) != len(sim_choices):
        raise ValueError("human and simulated choices must have the same length")
    if not human_choices:
        return {"choice_accuracy": 0.0, "js_divergence": 0.0, "n_steps": 0.0}

    support = sorted(set(human_choices) | set(sim_choices))
    matches = sum(int(a == b) for a, b in zip(human_choices, sim_choices))
    return {
        "choice_accuracy": matches / len(human_choices),
        "js_divergence": _js_divergence(
            _distribution(human_choices, support),
            _distribution(sim_choices, support)),
        "n_steps": float(len(human_choices)),
    }


def _risk_group(lam: float, gam: float) -> str:
    total = lam + gam
    if total <= 0.0:
        return "seeking"
    if total < 0.3:
        return "neutral"
    return "averse"


def preference_fidelity(
    human_params: Dict[str, Tuple[float, float]],
    sim_params: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    from scipy.stats import spearmanr

    users = sorted(set(human_params) & set(sim_params))
    if len(users) < 2:
        raise ValueError("preference_fidelity needs at least 2 shared users")

    hl = np.array([human_params[u][0] for u in users], dtype=float)
    hg = np.array([human_params[u][1] for u in users], dtype=float)
    sl = np.array([sim_params[u][0] for u in users], dtype=float)
    sg = np.array([sim_params[u][1] for u in users], dtype=float)

    def rho(a, b):
        value = spearmanr(a, b).correlation
        return float(value) if value == value else 0.0

    agreement = np.mean([
        _risk_group(*human_params[u]) == _risk_group(*sim_params[u]) for u in users])
    return {
        "lambda_rmse": float(np.sqrt(np.mean((hl - sl) ** 2))),
        "gamma_rmse": float(np.sqrt(np.mean((hg - sg) ** 2))),
        "lambda_mae": float(np.mean(np.abs(hl - sl))),
        "gamma_mae": float(np.mean(np.abs(hg - sg))),
        "lambda_spearman": rho(hl, sl),
        "gamma_spearman": rho(hg, sg),
        "risk_group_agreement": float(agreement),
        "n_users": float(len(users)),
    }


def dtw_distance(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n, m = x.size, y.size
    if n == 0 or m == 0:
        return 0.0
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(x[i - 1] - y[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m])


def _switch_rate(choices: Sequence[str]) -> float:
    if len(choices) < 2:
        return 0.0
    return sum(int(a != b) for a, b in zip(choices, choices[1:])) / (len(choices) - 1)


def temporal_fidelity(
    human_choices: Sequence[str],
    sim_choices: Sequence[str],
    market_returns: Sequence[float],
) -> Dict[str, float]:
    if len(human_choices) != len(sim_choices):
        raise ValueError("human and simulated choices must have the same length")

    human_switches = [0.0] + [
        float(a != b) for a, b in zip(human_choices, human_choices[1:])]
    sim_switches = [0.0] + [
        float(a != b) for a, b in zip(sim_choices, sim_choices[1:])]

    corr = 0.0
    returns = np.asarray(market_returns[: len(sim_switches)], dtype=float)
    switches = np.asarray(sim_switches[: returns.size], dtype=float)
    if returns.size >= 2 and returns.std() > 1e-12 and switches.std() > 1e-12:
        corr = float(np.corrcoef(returns, switches)[0, 1])

    return {
        "switch_rate_human": _switch_rate(human_choices),
        "switch_rate_sim": _switch_rate(sim_choices),
        "switch_rate_gap": abs(_switch_rate(human_choices) - _switch_rate(sim_choices)),
        "drawdown_response_corr": corr,
        "dtw_distance": dtw_distance(human_switches, sim_switches),
    }


def _choice_entropy(choices: Sequence[str]) -> float:
    if not choices:
        return 0.0
    counts = np.array(list(Counter(choices).values()), dtype=float)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def _between_user_variance(by_user: Dict[str, Sequence[str]]) -> float:
    """Mean pairwise disagreement rate between users' trajectories."""
    users = sorted(by_user)
    if len(users) < 2:
        return 0.0
    gaps = []
    for a, b in combinations(users, 2):
        pa, pb = by_user[a], by_user[b]
        length = min(len(pa), len(pb))
        if length:
            gaps.append(
                sum(int(x != y) for x, y in zip(pa[:length], pb[:length])) / length)
    return float(np.mean(gaps)) if gaps else 0.0


def diversity_fidelity(
    human_by_user: Dict[str, Sequence[str]],
    sim_by_user: Dict[str, Sequence[str]],
) -> Dict[str, float]:
    """Does the simulator preserve heterogeneity, or collapse toward one user?"""
    human_entropy = float(np.mean(
        [_choice_entropy(v) for v in human_by_user.values()] or [0.0]))
    sim_entropy = float(np.mean(
        [_choice_entropy(v) for v in sim_by_user.values()] or [0.0]))
    human_var = _between_user_variance(human_by_user)
    sim_var = _between_user_variance(sim_by_user)
    return {
        "entropy_human": human_entropy,
        "entropy_sim": sim_entropy,
        "entropy_gap": human_entropy - sim_entropy,
        "between_user_variance_human": human_var,
        "between_user_variance_sim": sim_var,
        "variance_ratio": (sim_var / human_var) if human_var > 1e-12 else 1.0,
    }


def benchmark_fidelity(
    human_scores_by_model: Dict[str, float],
    sim_scores_by_model: Dict[str, float],
) -> Dict[str, float]:
    """Does synthetic evaluation reach the same scientific conclusions?"""
    from scipy.stats import kendalltau, spearmanr

    models = sorted(set(human_scores_by_model) & set(sim_scores_by_model))
    if len(models) < 2:
        raise ValueError("benchmark_fidelity needs at least 2 shared models")

    x = [human_scores_by_model[m] for m in models]
    y = [sim_scores_by_model[m] for m in models]

    agree = total = 0
    human_gaps, sim_gaps = [], []
    for a, b in combinations(models, 2):
        dh = human_scores_by_model[a] - human_scores_by_model[b]
        ds = sim_scores_by_model[a] - sim_scores_by_model[b]
        human_gaps.append(dh)
        sim_gaps.append(ds)
        if dh == 0 or ds == 0:
            continue
        total += 1
        agree += int((dh > 0) == (ds > 0))

    effect_corr = 0.0
    if len(human_gaps) >= 2:
        hg, sg = np.asarray(human_gaps), np.asarray(sim_gaps)
        if hg.std() > 1e-12 and sg.std() > 1e-12:
            effect_corr = float(np.corrcoef(hg, sg)[0, 1])

    def safe(value):
        return float(value) if value == value else 0.0

    return {
        "kendall_tau": safe(kendalltau(x, y).correlation),
        "spearman_rho": safe(spearmanr(x, y).correlation),
        "pairwise_winner_agreement": (agree / total) if total else 1.0,
        "effect_size_correlation": effect_corr,
        "n_models": float(len(models)),
    }


SIGNATURE_DIMENSIONS = ("EAS_utility", "EAS_momentum", "EAS_safety")


def diagnostic_signature(
    scored: "pd.DataFrame",
    dimensions: Sequence[str] = SIGNATURE_DIMENSIONS,
) -> Dict[str, Dict[str, float]]:
    """Each model's characteristic profile across the reference views.

    Two user sources can produce the same overall score while disagreeing about
    *why* a model scores that way; the signature is what makes that visible
    (spec §5.10).
    """
    available = [d for d in dimensions if d in scored.columns]
    grouped = scored.groupby("model")[available].mean()
    return {str(model): {d: float(row[d]) for d in available}
            for model, row in grouped.iterrows()}


def signature_agreement(
    human_signatures: Dict[str, Dict[str, float]],
    sim_signatures: Dict[str, Dict[str, float]],
) -> "pd.DataFrame":
    """Per-model comparison of diagnostic signatures."""
    import pandas as pd

    rows = []
    for model in sorted(set(human_signatures) & set(sim_signatures)):
        human, simulated = human_signatures[model], sim_signatures[model]
        shared = [d for d in human if d in simulated]
        hv = np.array([human[d] for d in shared], dtype=float)
        sv = np.array([simulated[d] for d in shared], dtype=float)

        denominator = float(np.linalg.norm(hv) * np.linalg.norm(sv))
        row = {
            "model": model,
            "cosine_similarity": (float(np.dot(hv, sv) / denominator)
                                  if denominator > 1e-12 else 0.0),
            "euclidean_distance": float(np.linalg.norm(hv - sv)),
            "n_dimensions": float(len(shared)),
        }
        for dimension in shared:
            row[f"delta_{dimension}"] = simulated[dimension] - human[dimension]
        rows.append(row)
    return pd.DataFrame(rows)


def history_gain_pattern(
    ablation_table: "pd.DataFrame",
    baseline_condition: str,
    metric: str = "mean",
) -> Dict[str, Dict[str, float]]:
    """How much each history condition lifts each model above the baseline."""
    if baseline_condition not in set(ablation_table["condition_name"]):
        raise ValueError(
            f"baseline condition {baseline_condition!r} is not in the table")

    out: Dict[str, Dict[str, float]] = {}
    for model, block in ablation_table.groupby("model"):
        indexed = block.set_index("condition_name")[metric]
        if baseline_condition not in indexed.index:
            continue
        base = float(indexed.loc[baseline_condition])
        out[str(model)] = {
            str(condition): float(value) - base
            for condition, value in indexed.items()
            if condition != baseline_condition
        }
    return out
