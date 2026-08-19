"""Simulator bias and error stratification (spec §5.6).

Aggregate fidelity hides where a simulator fails. These routines split the
error by participant covariate and test the four directional biases the
proposal names: excess rationality, excess risk aversion, excess momentum
following, and collapsed between-user diversity.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .metrics_sim import _between_user_variance
from .stats import clustered_bootstrap_ci, cohens_d, paired_permutation_test

USER_STRATA = ("risk_group", "experience_level", "regime", "agrees_with_utility")

_VIEWS = ("utility", "momentum", "safety")


def stratified_fidelity(
    fidelity: pd.DataFrame,
    covariates: pd.DataFrame,
    metric: str,
    strata: Sequence[str] = USER_STRATA,
    seed: int = 0,
) -> pd.DataFrame:
    """Fidelity split by participant covariate, with user-clustered intervals."""
    merged = fidelity.merge(covariates, on="user", how="inner")
    rows: List[Dict[str, Any]] = []
    for stratum in strata:
        if stratum not in merged.columns:
            raise ValueError(f"{stratum!r} is not a column of the covariates")
        for level, block in merged.groupby(stratum):
            mean, lo, hi = clustered_bootstrap_ci(
                block[metric].to_numpy(), block["user"].to_numpy(), seed=seed)
            rows.append({
                "stratum": stratum, "level": level, "metric": metric,
                "mean": mean, "lo": lo, "hi": hi,
                "n_users": int(block["user"].nunique()),
            })
    return pd.DataFrame(rows)


def choice_position_profile(
    choices: Sequence[str], ranks_by_step: Dict[int, Dict[str, List[str]]]
) -> Dict[str, float]:
    """Mean normalised position of the chosen asset in each reference view.

    0.0 means the choice always sat at the top of that ranking, 1.0 at the
    bottom. A lower utility_position means more utility-aligned behaviour.
    """
    steps = sorted(ranks_by_step)
    totals: Dict[str, List[float]] = {view: [] for view in _VIEWS}
    scored = 0
    for index, choice in enumerate(choices):
        if index >= len(steps):
            break
        views = ranks_by_step[steps[index]]
        if not all(choice in views[view] for view in _VIEWS):
            continue
        scored += 1
        for view in _VIEWS:
            ranking = views[view]
            totals[view].append(ranking.index(choice) / max(1, len(ranking) - 1))

    out = {f"{view}_position":
           (float(np.mean(totals[view])) if totals[view] else float("nan"))
           for view in _VIEWS}
    out["n_scored"] = float(scored)
    return out


_BIAS_DIRECTIONS = {
    "excess_rationality": ("simulator_more_rational", "simulator_less_rational"),
    "excess_risk_aversion": ("simulator_more_risk_averse",
                             "simulator_less_risk_averse"),
    "excess_momentum": ("simulator_more_momentum", "simulator_less_momentum"),
}


def systematic_bias(
    human_choices_by_user: Dict[str, Sequence[str]],
    sim_choices_by_user: Dict[str, Sequence[str]],
    ranks_by_step_by_user: Dict[str, Dict[int, Dict[str, List[str]]]],
    n_perm: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """The four directional biases the proposal asks about.

    For the three behavioural ones a NEGATIVE diff means the simulator sits
    closer to the top of that view than the human does -- i.e. it over-does it.
    """
    users = sorted(set(human_choices_by_user) & set(sim_choices_by_user)
                   & set(ranks_by_step_by_user))
    human_profiles, sim_profiles = {}, {}
    for user in users:
        ranks = ranks_by_step_by_user[user]
        human_profiles[user] = choice_position_profile(
            human_choices_by_user[user], ranks)
        sim_profiles[user] = choice_position_profile(
            sim_choices_by_user[user], ranks)

    rows: List[Dict[str, Any]] = []
    for test, view in (("excess_rationality", "utility"),
                       ("excess_risk_aversion", "safety"),
                       ("excess_momentum", "momentum")):
        key = f"{view}_position"
        human = np.array([human_profiles[u][key] for u in users], dtype=float)
        simulated = np.array([sim_profiles[u][key] for u in users], dtype=float)
        mask = ~(np.isnan(human) | np.isnan(simulated))
        kept = [u for u, keep in zip(users, mask) if keep]
        human, simulated = human[mask], simulated[mask]

        if len(kept) >= 2:
            diff, p = paired_permutation_test(
                simulated, human, kept, n_perm=n_perm, seed=seed)
        else:
            diff, p = float("nan"), float("nan")

        more, less = _BIAS_DIRECTIONS[test]
        if not np.isfinite(diff) or abs(diff) < 1e-9:
            direction = "no_difference"
        else:
            direction = more if diff < 0 else less

        rows.append({
            "test": test, "view": view,
            "human": float(np.mean(human)) if human.size else float("nan"),
            "simulated": float(np.mean(simulated)) if simulated.size else float("nan"),
            "diff": diff, "p_value": p,
            "cohens_d": cohens_d(simulated, human),
            "direction": direction, "n_users": float(len(kept)),
        })

    human_variance = _between_user_variance(
        {u: human_choices_by_user[u] for u in users})
    sim_variance = _between_user_variance(
        {u: sim_choices_by_user[u] for u in users})
    gap = sim_variance - human_variance
    rows.append({
        "test": "reduced_between_user_variance", "view": "diversity",
        "human": human_variance, "simulated": sim_variance,
        "diff": gap, "p_value": float("nan"), "cohens_d": float("nan"),
        "direction": ("no_difference" if abs(gap) < 1e-9
                      else "simulator_less_diverse" if gap < 0
                      else "simulator_more_diverse"),
        "n_users": float(len(users)),
    })
    return pd.DataFrame(rows)


def plausibility_vs_fidelity(
    dialogue_scores: Dict[str, float],
    fidelity_scores: Dict[str, float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Any]:
    """Does linguistic plausibility predict behavioural fidelity?

    The proposal treats this as an open question, not an assumption: a
    near-zero correlation is a finding, not a failure.
    """
    users = sorted(set(dialogue_scores) & set(fidelity_scores))
    if len(users) < 3:
        raise ValueError("plausibility_vs_fidelity needs at least 3 shared users")

    x = np.array([dialogue_scores[u] for u in users], dtype=float)
    y = np.array([fidelity_scores[u] for u in users], dtype=float)

    def rho(a, b):
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        value = spearmanr(a, b).correlation
        return float(value) if value == value else 0.0

    point = rho(x, y)
    rng = np.random.default_rng(seed)
    draws = [rho(x[i], y[i]) for i in
             (rng.integers(0, len(users), len(users)) for _ in range(n_boot))]
    array = np.asarray(draws, dtype=float)
    lo, hi = np.quantile(array, [alpha / 2, 1 - alpha / 2])
    return {"spearman": point, "lo": float(lo), "hi": float(hi),
            "n_users": len(users)}
