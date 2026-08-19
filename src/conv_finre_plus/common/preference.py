"""Temporally causal lambda/gamma estimation (spec §3.3, §9-R1)."""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .market import MarketTape
from .schemas import PreferenceEstimate
from .utility import UtilityFeatures, extract_features, utility_scores

SIGN_BOUNDS: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    "constrained": ((0.0, 20.0), (0.0, 20.0)),
    "free": ((-20.0, 20.0), (-20.0, 20.0)),
}

PROTOCOLS = ("prefix_only", "questionnaire_only", "informed_prior", "oracle")

# `informed_prior` means "shrink toward a supplied prior, then let behavioural
# evidence take over". Where that prior comes from is a separate decision --
# see fit_loo_population_priors (behaviour) and fit_loo_priors (questionnaire).
PRIOR_SOURCES = ("zero", "population_loo", "questionnaire_loo")


class ChoiceObservation(NamedTuple):
    step: int
    feats: UtilityFeatures
    chosen_idx: int


def build_trajectory(
    tape: MarketTape,
    selections: Sequence[Dict[str, Any]],
    tickers: List[str],
    utility_model: str = "primary",
) -> List[ChoiceObservation]:
    index = {t: i for i, t in enumerate(tickers)}
    out: List[ChoiceObservation] = []
    for sel in selections:
        step = int(sel["step"])
        if step > tape.n_steps:
            continue
        feats = extract_features(
            tape.snapshot(step), tickers, model=utility_model, standardize=True
        )
        out.append(
            ChoiceObservation(step=step, feats=feats, chosen_idx=index[sel["asset"]])
        )
    return sorted(out, key=lambda o: o.step)


def negative_log_likelihood(
    traj: Sequence[ChoiceObservation], lam: float, gam: float
) -> float:
    total = 0.0
    for obs in traj:
        u = utility_scores(obs.feats, lam, gam)
        u = u - float(np.max(u))
        probs = np.exp(u) / (float(np.sum(np.exp(u))) + 1e-10)
        total -= float(np.log(probs[obs.chosen_idx] + 1e-10))
    return total


def hit_rate(traj: Sequence[ChoiceObservation], lam: float, gam: float) -> float:
    if not traj:
        return 0.0
    hits = sum(
        int(np.argmax(utility_scores(o.feats, lam, gam)) == o.chosen_idx) for o in traj
    )
    return hits / len(traj)


def fit_map(
    traj: Sequence[ChoiceObservation],
    prior: Tuple[float, float] = (0.0, 0.0),
    precision: float = 0.01,
    sign: str = "constrained",
) -> Tuple[float, float]:
    """MAP estimate under a Gaussian prior centred on ``prior``.

    With prior=(0,0) the penalty reduces to the original L2 term, so the
    published full-horizon numbers are reproduced exactly.
    """
    if sign not in SIGN_BOUNDS:
        raise ValueError(f"unknown sign {sign!r}; expected one of {tuple(SIGN_BOUNDS)}")
    bounds = SIGN_BOUNDS[sign]

    if not traj:
        return (
            float(np.clip(prior[0], *bounds[0])),
            float(np.clip(prior[1], *bounds[1])),
        )

    def objective(p: np.ndarray) -> float:
        lam, gam = float(p[0]), float(p[1])
        penalty = precision * ((lam - prior[0]) ** 2 + (gam - prior[1]) ** 2)
        return negative_log_likelihood(traj, lam, gam) + penalty

    # Deterministic multi-start. The origin is a stationary-looking point for
    # sign-constrained fits and a poor start for sign-free ones, so we always
    # try the published production start plus a small fixed grid and keep the
    # best objective. No randomness: results are reproducible.
    centre = (
        float(np.clip(prior[0], *bounds[0])),
        float(np.clip(prior[1], *bounds[1])),
    )
    starts = [centre, (1.0, 1.0)]
    if sign == "free":
        starts += [(1.0, -1.0), (-1.0, -1.0), (0.5, 0.5)]

    best: Optional[Tuple[float, float]] = None
    best_value = float("inf")
    for start in starts:
        x0 = [
            float(np.clip(start[0], *bounds[0])),
            float(np.clip(start[1], *bounds[1])),
        ]
        res = minimize(objective, x0=x0, bounds=list(bounds), method="L-BFGS-B")
        value = float(res.fun)
        if value < best_value - 1e-12:
            best_value = value
            best = (float(res.x[0]), float(res.x[1]))
    assert best is not None
    return best


def estimate_preference(
    protocol: str,
    sign: str,
    traj: Sequence[ChoiceObservation],
    step_t: int,
    prior: Tuple[float, float] = (0.0, 0.0),
    precision: float = 0.01,
) -> PreferenceEstimate:
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; expected one of {PROTOCOLS}")

    if protocol == "questionnaire_only":
        evidence: List[ChoiceObservation] = []
        centre = prior
    elif protocol == "oracle":
        evidence = list(traj)
        centre = (0.0, 0.0)
    elif protocol == "prefix_only":
        evidence = [o for o in traj if o.step < step_t]
        centre = (0.0, 0.0)
    else:  # informed_prior: shrink toward the supplied prior, update on prefix
        evidence = [o for o in traj if o.step < step_t]
        centre = prior

    lam, gam = fit_map(evidence, prior=centre, precision=precision, sign=sign)
    return PreferenceEstimate(
        protocol=protocol,
        sign=sign,
        lambda_value=lam,
        gamma_value=gam,
        n_evidence_steps=len(evidence),
    )


def fit_loo_priors(
    risk_features: pd.DataFrame,
    oracle_params: Dict[Any, Tuple[float, float]],
    alpha: float = 1.0,
) -> Dict[Any, Tuple[float, float]]:
    """Leave-one-user-out ridge mapping questionnaire features -> (lambda, gamma).

    The prior for user i never sees user i's own trajectory, so it does not
    break temporal causality (spec §9-R1).
    """
    from sklearn.linear_model import Ridge

    users = [u for u in risk_features.index if u in oracle_params]
    if len(users) < 2:
        raise ValueError("fit_loo_priors needs at least 2 users")

    X = risk_features.loc[users].to_numpy(dtype=float)
    Y = np.array([oracle_params[u] for u in users], dtype=float)

    priors: Dict[Any, Tuple[float, float]] = {}
    for pos, user in enumerate(users):
        mask = np.ones(len(users), dtype=bool)
        mask[pos] = False
        model = Ridge(alpha=alpha).fit(X[mask], Y[mask])
        pred = model.predict(X[pos : pos + 1])[0]
        priors[user] = (float(pred[0]), float(pred[1]))
    return priors


def fit_loo_population_priors(
    oracle_params: Dict[Any, Tuple[float, float]],
) -> Dict[Any, Tuple[float, float]]:
    """Leave-one-user-out population prior, sourced from behaviour alone.

    The prior for user i is the mean of the OTHER users' behaviourally fitted
    parameters. It never touches self-report and never sees user i's own
    trajectory, so it neither imports questionnaire noise nor breaks temporal
    causality. It exists to keep early steps off the degenerate (0, 0) corner,
    not to personalise them: before any behaviour is observed there is no
    individual information to personalise with, and the estimates should say so.
    """
    users = sorted(oracle_params)
    if len(users) < 2:
        raise ValueError("fit_loo_population_priors needs at least 2 users")

    out: Dict[Any, Tuple[float, float]] = {}
    for user in users:
        others = np.array([oracle_params[v] for v in users if v != user],
                          dtype=float)
        out[user] = (float(others[:, 0].mean()), float(others[:, 1].mean()))
    return out
