"""RQ1 preference-recoverability diagnostics (spec §7.3).

These are the checks that produced the spec's §2 findings, made repeatable so
they rerun automatically whenever the data or the utility definition changes.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2, kendalltau

from ..common.market import MarketTape
from ..common.preference import (
    ChoiceObservation,
    fit_map,
    hit_rate,
    negative_log_likelihood,
)
from ..common.references import build_reference_views

_BOUND_TOLERANCE = 1e-6


def identification_report(
    trajectory: Sequence[ChoiceObservation],
    sign: str = "constrained",
    precision: float = 0.01,
) -> Dict[str, Any]:
    lam, gam = fit_map(trajectory, precision=precision, sign=sign)

    n_options = len(trajectory[0].feats.gain) if trajectory else 1
    nll_fitted = negative_log_likelihood(trajectory, lam, gam)
    nll_zero = negative_log_likelihood(trajectory, 0.0, 0.0)
    nll_uniform = len(trajectory) * float(np.log(n_options))

    # Likelihood ratio against the risk-neutral null, 2 free parameters.
    unregularised = fit_map(trajectory, precision=0.0, sign=sign)
    d_nll = max(0.0, nll_zero - negative_log_likelihood(trajectory, *unregularised))

    bounds_hit = (
        abs(lam) < _BOUND_TOLERANCE or abs(gam) < _BOUND_TOLERANCE
        or abs(abs(lam) - 20.0) < _BOUND_TOLERANCE
        or abs(abs(gam) - 20.0) < _BOUND_TOLERANCE
    )
    return {
        "lambda": lam,
        "gamma": gam,
        "hit_rate": hit_rate(trajectory, lam, gam),
        "nll_fitted": nll_fitted,
        "nll_zero": nll_zero,
        "nll_uniform": nll_uniform,
        "d_nll": d_nll,
        "lr_pvalue": float(chi2.sf(2 * d_nll, df=2)),
        "pseudo_r2": float(1.0 - nll_fitted / nll_uniform) if nll_uniform else 0.0,
        "at_bound": bool(bounds_hit),
        "degenerate": bool(abs(lam) < _BOUND_TOLERANCE and abs(gam) < _BOUND_TOLERANCE),
        "n_steps": len(trajectory),
    }


def cohort_identification(
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    sign: str = "constrained",
    precision: float = 0.01,
) -> pd.DataFrame:
    rows = []
    for user, trajectory in trajectories.items():
        report = identification_report(trajectory, sign=sign, precision=precision)
        report["user"] = user
        report["sign"] = sign
        rows.append(report)
    frame = pd.DataFrame(rows)
    ordered = ["user", "sign", "lambda", "gamma", "hit_rate", "d_nll",
               "lr_pvalue", "pseudo_r2", "at_bound", "degenerate", "n_steps"]
    return frame[ordered + [c for c in frame.columns if c not in ordered]]


def cross_user_separation(
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    params: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    """Score every user's trajectory under every user's parameters.

    If the parameterisation captures individual differences, each user's own
    parameters should fit their own trajectory best.
    """
    users = sorted(set(trajectories) & set(params))
    diagonal_best = 0
    for user in users:
        values = [negative_log_likelihood(trajectories[user], *params[other])
                  for other in users]
        if users[int(np.argmin(values))] == user:
            diagonal_best += 1
    return {
        "diagonal_best_rate": diagonal_best / len(users) if users else 0.0,
        "n_users": float(len(users)),
        "chance_rate": 1.0 / len(users) if users else 0.0,
    }


def label_discriminativeness(
    tape: MarketTape,
    tickers: List[str],
    params: Dict[str, Tuple[float, float]],
    utility_model: str = "primary",
) -> Dict[str, float]:
    """How different are the utility rankings across users at the same step?

    A mean tau near 1.0 means every user gets essentially the same label, i.e.
    the 'personalised' target carries no personalisation.
    """
    users = sorted(params)
    ranks: Dict[str, List[List[str]]] = {}
    for user in users:
        lam, gam = params[user]
        ranks[user] = [
            build_reference_views(
                tape.snapshot(step), tickers,
                lam_c=lam, gam_c=gam, lam_f=lam, gam_f=gam,
                utility_model=utility_model,
            ).utility_rank
            for step in range(1, tape.n_steps + 1)
        ]

    taus: List[float] = []
    distinct: List[int] = []
    for index in range(tape.n_steps):
        for a, b in combinations(users, 2):
            ra, rb = ranks[a][index], ranks[b][index]
            position = {t: i for i, t in enumerate(rb)}
            value = kendalltau(
                list(range(len(ra))), [position[t] for t in ra]).correlation
            taus.append(float(value) if value == value else 0.0)
        distinct.append(len({ranks[u][index][0] for u in users}))

    return {
        "mean_cross_user_tau": float(np.mean(taus)) if taus else 0.0,
        "mean_distinct_top1": float(np.mean(distinct)) if distinct else 0.0,
        "n_users": float(len(users)),
    }


def prefix_convergence(
    trajectory: Sequence[ChoiceObservation],
    sign: str = "free",
    prior: Tuple[float, float] = (0.0, 0.0),
    precision: float = 0.01,
    steps: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Parameter path as behavioural evidence accumulates (spec §5.5)."""
    from ..common.utility import utility_scores

    ordered = sorted(trajectory, key=lambda o: o.step)
    chosen = list(steps) if steps is not None else [o.step for o in ordered]

    rows = []
    previous: Optional[Tuple[float, float]] = None
    for step in chosen:
        evidence = [o for o in ordered if o.step < step]
        lam, gam = fit_map(evidence, prior=prior, precision=precision, sign=sign)

        heldout = float("nan")
        current = next((o for o in ordered if o.step == step), None)
        if current is not None:
            u = utility_scores(current.feats, lam, gam)
            u = u - float(np.max(u))
            probs = np.exp(u) / (float(np.sum(np.exp(u))) + 1e-10)
            heldout = float(np.log(probs[current.chosen_idx] + 1e-10))

        delta = (float(np.hypot(lam - previous[0], gam - previous[1]))
                 if previous is not None else float("nan"))
        rows.append({
            "step": step,
            "n_evidence": len(evidence),
            "lambda": lam,
            "gamma": gam,
            "param_delta": delta,
            "heldout_logprob": heldout,
        })
        previous = (lam, gam)
    return pd.DataFrame(rows)
