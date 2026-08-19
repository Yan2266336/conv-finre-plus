"""Signal-dependence analysis within a single market window (spec §4.2, §5.12).

Section 4.2 raises a specific worry: when a market trends, the Rational Utility
and Market Momentum views line up, and a model that merely chases momentum
scores well on utility alignment without doing any personalisation. The test is
therefore not "which regime is this" but "does a model's alignment survive when
momentum stops being a shortcut".

That question needs variation in the agreement between the two views, not
separate market episodes -- so it can be answered inside one window, with the
dialogue, the market and the human choices all mutually consistent. Replaying
a different market period would widen the range of that agreement, but at the
cost of pairing a conversation about one market with prices from another.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from ..common.market import MarketTape
from ..common.preference import ChoiceObservation, estimate_preference
from ..common.references import ReferenceViews, build_reference_views
from .metrics_rec import undcg
from .stats import clustered_bootstrap_ci

REFERENCE_RANKERS = ("oracle_reference", "pure_momentum", "pure_safety", "random")


def step_market_profile(tape: MarketTape) -> pd.DataFrame:
    """Per-step cross-sectional market characteristics."""
    rows = []
    for step in range(1, tape.n_steps + 1):
        snapshot = tape.snapshot(step)
        mu = np.array([snapshot[t].mu for t in tape.tickers])
        rows.append({
            "step": step,
            "date": tape.date_of(step),
            "mean_mu": float(mu.mean()),
            "sd_mu": float(mu.std()),
            "mean_mdd": float(np.mean([snapshot[t].mdd for t in tape.tickers])),
            "mean_vol": float(np.mean([snapshot[t].vol for t in tape.tickers])),
        })
    return pd.DataFrame(rows)


def _views(
    tape: MarketTape, step: int, params: Tuple[float, float],
    utility_model: str = "primary",
) -> ReferenceViews:
    lam, gam = params
    return build_reference_views(
        tape.snapshot(step), tape.tickers,
        lam_c=lam, gam_c=gam, lam_f=lam, gam_f=gam,
        utility_model=utility_model)


def _tau(a: Sequence[str], b: Sequence[str]) -> float:
    position = {t: i for i, t in enumerate(b)}
    value = kendalltau(list(range(len(a))), [position[t] for t in a]).correlation
    return float(value) if value == value else 0.0


def _reference_rank(views: ReferenceViews, reference: str) -> List[str]:
    return views.revealed_rank if reference == "revealed" else views.utility_rank


def _reference_scores(views: ReferenceViews, reference: str) -> Dict[str, float]:
    return (views.revealed_scores_map if reference == "revealed"
            else views.utility_scores_map)


def utility_momentum_agreement(
    tape: MarketTape,
    params: Dict[str, Tuple[float, float]],
    reference: str = "revealed",
    utility_model: str = "primary",
) -> pd.DataFrame:
    """Per (step, user) Kendall tau between the scoring reference and momentum.

    High tau means momentum is a shortcut to a good score at that step; the
    diagnostic value of a step comes from tau being LOW.
    """
    rows = []
    for step in range(1, tape.n_steps + 1):
        for user, param in params.items():
            views = _views(tape, step, param, utility_model)
            rows.append({
                "step": step,
                "user": user,
                "tau_reference_vs_momentum": _tau(
                    _reference_rank(views, reference), views.momentum_rank),
            })
    return pd.DataFrame(rows)


def reference_ranker_scores(
    tape: MarketTape,
    params: Dict[str, Tuple[float, float]],
    ranker: str,
    reference: str = "revealed",
    utility_model: str = "primary",
    gain: str = "exp_k3",
    seed: int = 0,
) -> pd.DataFrame:
    """Score a synthetic ranker, to anchor the interpretation of real models.

    ``oracle_reference`` and ``pure_momentum`` bracket the question: the first
    tracks the target exactly whatever momentum does, the second is a pure
    momentum chaser by construction. A real model's slope is only readable
    against those two.
    """
    if ranker not in REFERENCE_RANKERS:
        raise ValueError(
            f"unknown reference ranker {ranker!r}; expected one of {REFERENCE_RANKERS}")

    rng = np.random.default_rng(seed)
    rows = []
    for step in range(1, tape.n_steps + 1):
        for user, param in params.items():
            views = _views(tape, step, param, utility_model)
            target = _reference_rank(views, reference)
            if ranker == "oracle_reference":
                prediction = list(target)
            elif ranker == "pure_momentum":
                prediction = list(views.momentum_rank)
            elif ranker == "pure_safety":
                prediction = list(views.safety_rank)
            else:
                prediction = list(rng.permutation(tape.tickers))
            rows.append({
                "model": ranker,
                "user_id": user,
                "step": step,
                "perm_valid": True,
                "uNDCG": undcg(prediction, target, gain=gain,
                               scores=_reference_scores(views, reference)),
            })
    return pd.DataFrame(rows)


def signal_dependence(
    scored: pd.DataFrame,
    agreement: pd.DataFrame,
    metric: str = "uNDCG",
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Does a model's score depend on momentum being a shortcut?

    Regresses the per-(user, step) metric on that cell's reference-vs-momentum
    agreement. A slope near zero means the model tracks the target whether or
    not momentum happens to agree with it; a clearly positive slope means its
    apparent alignment rides on that agreement.
    """
    merged = scored.merge(
        agreement.rename(columns={"user": "user_id"}),
        on=["user_id", "step"], how="inner")
    if merged.empty:
        raise ValueError("no overlapping (user_id, step) between scores and agreement")

    # A partial id-namespace mismatch is the dangerous case: some models join,
    # others silently vanish and the table still looks plausible. Harness output
    # is keyed User_0..User_n while trajectories are keyed by participant name,
    # so this is easy to hit. Fail loudly instead.
    lost = sorted(set(scored["model"]) - set(merged["model"]))
    if lost:
        raise ValueError(
            f"{len(lost)} model(s) lost every row when joining scores to "
            f"agreement: {lost[:5]}. The user_id namespaces differ -- scores use "
            f"{sorted(set(scored['user_id']))[:3]}, agreement uses "
            f"{sorted(set(agreement['user']))[:3]}. Map one onto the other first."
        )

    rows = []
    for model, block in merged.groupby("model"):
        x = block["tau_reference_vs_momentum"].to_numpy(dtype=float)
        y = block[metric].to_numpy(dtype=float)
        users = block["user_id"].to_numpy()

        def slope_of(xs, ys):
            if xs.size < 2 or np.std(xs) < 1e-12:
                return 0.0
            return float(np.polyfit(xs, ys, 1)[0])

        point = slope_of(x, y)
        # A perfect tracker scores a constant 1.0, for which a correlation is
        # undefined rather than zero-but-meaningful; report 0 and move on.
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            rho = 0.0
        else:
            value = spearmanr(x, y).correlation
            rho = float(value) if value == value else 0.0

        unique = np.unique(users)
        index_by_user = {u: np.flatnonzero(users == u) for u in unique}
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_boot):
            drawn = rng.choice(unique, size=unique.size, replace=True)
            picked = np.concatenate([index_by_user[u] for u in drawn])
            draws.append(slope_of(x[picked], y[picked]))
        array = np.asarray(draws, dtype=float)
        lo, hi = np.quantile(array, [0.025, 0.975])

        mean, mean_lo, mean_hi = clustered_bootstrap_ci(y, users, seed=seed)
        rows.append({
            "model": model,
            "metric": metric,
            "mean": mean, "mean_lo": mean_lo, "mean_hi": mean_hi,
            "slope": point, "slope_lo": float(lo), "slope_hi": float(hi),
            "spearman": rho,
            "depends_on_momentum": bool(lo > 0.0),
            "n_users": int(unique.size),
            "n_cells": int(len(block)),
        })
    return pd.DataFrame(rows).sort_values("slope").reset_index(drop=True)


def personalisation_curve(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Dict[str, Tuple[float, float]],
    protocol: str = "informed_prior",
    sign: str = "free",
    reference: str = "revealed",
    utility_model: str = "primary",
) -> pd.DataFrame:
    """How different the labels are across users at each step.

    Step 1 has no behavioural evidence, so every user necessarily gets almost
    the same label; the curve shows personalisation appearing as choices
    accumulate. That shape is the RQ1 answer, not a defect to be engineered away.
    """
    users = sorted(trajectories)
    rows = []
    for step in range(1, tape.n_steps + 1):
        params = {}
        for user in users:
            estimate = estimate_preference(
                protocol, sign, trajectories[user], step,
                prior=priors.get(user, (0.0, 0.0)))
            params[user] = (estimate.lambda_value, estimate.gamma_value)

        ranks = {u: _reference_rank(_views(tape, step, params[u], utility_model),
                                    reference)
                 for u in users}
        taus = [_tau(ranks[a], ranks[b]) for a, b in combinations(users, 2)]
        lams = [p[0] for p in params.values()]
        gams = [p[1] for p in params.values()]

        rows.append({
            "step": step,
            "n_evidence": step - 1,
            "cross_user_tau": float(np.mean(taus)) if taus else 1.0,
            "distinct_top1": len({ranks[u][0] for u in users}),
            "lambda_spread": float(max(lams) - min(lams)),
            "gamma_spread": float(max(gams) - min(gams)),
            "n_users": len(users),
        })
    return pd.DataFrame(rows)
