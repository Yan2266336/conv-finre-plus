"""RQ1 completeness: protocol comparison, questionnaire calibration and
stabilisation analysis (spec §5.5).

Section 5.5 asks three things the core diagnostics do not answer: how the four
estimation protocols compare, whether behaviourally estimated preferences agree
with the questionnaire, and how much history is needed before the estimates
settle.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, linregress, spearmanr

from ..common.market import MarketTape
from ..common.preference import (
    PROTOCOLS,
    ChoiceObservation,
    estimate_preference,
    fit_map,
    hit_rate,
    negative_log_likelihood,
)
from ..common.questionnaire import RISK_ITEMS
from ..common.references import build_reference_views
from ..common.utility import utility_scores


def _heldout_logprob(
    trajectory: Sequence[ChoiceObservation], step: int, lam: float, gam: float
) -> float:
    """Log-probability the model assigns to the choice actually made at `step`."""
    current = next((o for o in trajectory if o.step == step), None)
    if current is None:
        return float("nan")
    u = utility_scores(current.feats, lam, gam)
    u = u - float(np.max(u))
    probs = np.exp(u) / (float(np.sum(np.exp(u))) + 1e-10)
    return float(np.log(probs[current.chosen_idx] + 1e-10))


def protocol_comparison(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Dict[str, Tuple[float, float]],
    signs: Sequence[str] = ("constrained", "free"),
    protocols: Sequence[str] = PROTOCOLS,
    evaluation_step: Optional[int] = None,
) -> pd.DataFrame:
    """One row per (user, protocol, sign).

    ``heldout_logprob`` scores the last step under each protocol's parameters.
    For ``prefix_only`` and ``questionnaire_prior`` that step is genuinely held
    out (their evidence stops before it); ``oracle`` fits on the whole
    trajectory, so for it the number is IN-SAMPLE and not comparable as a
    predictive score. ``heldout_is_in_sample`` marks which rows are which --
    reading oracle's value as out-of-sample performance would flatter it.

    ``total_logprob`` is the whole-trajectory log-likelihood, which is what
    ``fit_map`` actually optimises; the sign-free fit dominates the constrained
    one on that column, but not necessarily on any single step.
    """
    rows: List[Dict[str, Any]] = []
    for user, trajectory in trajectories.items():
        ordered = sorted(trajectory, key=lambda o: o.step)
        last_step = evaluation_step or (ordered[-1].step if ordered else 1)
        for protocol in protocols:
            for sign in signs:
                estimate = estimate_preference(
                    protocol, sign, trajectory, step_t=last_step,
                    prior=priors.get(user, (0.0, 0.0)))
                in_sample = any(o.step == last_step for o in ordered) and \
                    protocol == "oracle"
                rows.append({
                    "user": user,
                    "protocol": protocol,
                    "sign": sign,
                    "lambda": estimate.lambda_value,
                    "gamma": estimate.gamma_value,
                    "n_evidence_steps": estimate.n_evidence_steps,
                    "hit_rate": hit_rate(trajectory, estimate.lambda_value,
                                         estimate.gamma_value),
                    "heldout_logprob": _heldout_logprob(
                        ordered, last_step,
                        estimate.lambda_value, estimate.gamma_value),
                    "heldout_is_in_sample": in_sample,
                    "total_logprob": -negative_log_likelihood(
                        ordered, estimate.lambda_value, estimate.gamma_value),
                })
    return pd.DataFrame(rows)


def _ranks_for(tape: MarketTape, lam: float, gam: float) -> List[List[str]]:
    return [
        build_reference_views(tape.snapshot(step), tape.tickers,
                              lam_c=lam, gam_c=gam,
                              lam_f=lam, gam_f=gam).utility_rank
        for step in range(1, tape.n_steps + 1)
    ]


def _mean_tau(
    a: Sequence[Sequence[str]], b: Sequence[Sequence[str]]
) -> Tuple[float, float]:
    taus, top1 = [], []
    for ra, rb in zip(a, b):
        position = {t: i for i, t in enumerate(rb)}
        value = kendalltau(list(range(len(ra))), [position[t] for t in ra]).correlation
        taus.append(float(value) if value == value else 0.0)
        top1.append(float(ra[0] == rb[0]))
    return (float(np.mean(taus)) if taus else 0.0,
            float(np.mean(top1)) if top1 else 0.0)


def protocol_label_agreement(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Dict[str, Tuple[float, float]],
    sign: str = "free",
    reference_protocol: str = "oracle",
    protocols: Sequence[str] = PROTOCOLS,
) -> pd.DataFrame:
    """How much the induced utility labels move when the protocol changes."""
    rows: List[Dict[str, Any]] = []
    for protocol in protocols:
        taus, tops = [], []
        for user, trajectory in trajectories.items():
            ordered = sorted(trajectory, key=lambda o: o.step)
            last_step = ordered[-1].step if ordered else 1
            prior = priors.get(user, (0.0, 0.0))

            reference = estimate_preference(
                reference_protocol, sign, trajectory, last_step, prior=prior)
            candidate = estimate_preference(
                protocol, sign, trajectory, last_step, prior=prior)

            tau, top1 = _mean_tau(
                _ranks_for(tape, candidate.lambda_value, candidate.gamma_value),
                _ranks_for(tape, reference.lambda_value, reference.gamma_value))
            taus.append(tau)
            tops.append(top1)
        rows.append({
            "protocol": protocol,
            "reference_protocol": reference_protocol,
            "sign": sign,
            "mean_kendall_tau": float(np.mean(taus)) if taus else 0.0,
            "top1_agreement": float(np.mean(tops)) if tops else 0.0,
            "n_users": float(len(trajectories)),
        })
    return pd.DataFrame(rows)


def _aversion(params: Tuple[float, float]) -> float:
    return float(params[0] + params[1])


def _questionnaire_score(scores: Dict[str, float]) -> float:
    values = [scores[item] for item in RISK_ITEMS if item in scores]
    return float(np.mean(values)) if values else 0.5


def _risk_group_from_score(score: float) -> str:
    if score < 0.34:
        return "conservative"
    if score < 0.67:
        return "moderate"
    return "aggressive"


def _risk_group_from_params(params: Tuple[float, float]) -> str:
    value = _aversion(params)
    if value > 0.3:
        return "conservative"
    if value > 0.0:
        return "moderate"
    return "aggressive"


def questionnaire_calibration(
    risk_scores: Dict[str, Dict[str, float]],
    fitted_params: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    """Do behaviourally estimated preferences agree with the questionnaire?

    Reports rank correlation (do they order users the same way) and calibration
    (does the questionnaire predict the magnitude). A slope of 1 with intercept
    0 is perfect calibration; a strong correlation with a flat slope means the
    questionnaire ranks users well but does not scale.
    """
    users = sorted(set(risk_scores) & set(fitted_params))
    if len(users) < 3:
        raise ValueError("questionnaire_calibration needs at least 3 shared users")

    survey = np.array([_questionnaire_score(risk_scores[u]) for u in users])
    lam = np.array([fitted_params[u][0] for u in users])
    gam = np.array([fitted_params[u][1] for u in users])
    aversion = np.array([_aversion(fitted_params[u]) for u in users])

    def rho(a, b):
        value = spearmanr(a, b).correlation
        return float(value) if value == value else 0.0

    fit = linregress(survey, aversion)
    agreement = float(np.mean([
        _risk_group_from_score(_questionnaire_score(risk_scores[u]))
        == _risk_group_from_params(fitted_params[u])
        for u in users
    ]))
    return {
        "spearman_lambda": rho(survey, lam),
        "spearman_gamma": rho(survey, gam),
        "spearman_aversion": rho(survey, aversion),
        "calibration_slope": float(fit.slope),
        "calibration_intercept": float(fit.intercept),
        "r_squared": float(fit.rvalue ** 2),
        "risk_group_agreement": agreement,
        "n_users": float(len(users)),
    }


def questionnaire_calibration_bins(
    risk_scores: Dict[str, Dict[str, float]],
    fitted_params: Dict[str, Tuple[float, float]],
    n_bins: int = 4,
) -> pd.DataFrame:
    """Binned calibration curve: questionnaire bin -> mean fitted aversion."""
    users = sorted(set(risk_scores) & set(fitted_params))
    frame = pd.DataFrame({
        "user": users,
        "survey": [_questionnaire_score(risk_scores[u]) for u in users],
        "aversion": [_aversion(fitted_params[u]) for u in users],
    })
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    frame["bin"] = np.clip(
        np.digitize(frame["survey"], edges[1:-1], right=False), 0, n_bins - 1)

    rows = []
    for index in range(n_bins):
        block = frame[frame["bin"] == index]
        rows.append({
            "bin": index,
            "survey_lo": float(edges[index]),
            "survey_hi": float(edges[index + 1]),
            "mean_survey": float(block["survey"].mean()) if len(block) else float("nan"),
            "mean_aversion": float(block["aversion"].mean()) if len(block) else float("nan"),
            "n_users": int(len(block)),
        })
    return pd.DataFrame(rows)


def steps_to_stabilise(
    convergence: pd.DataFrame, tol: float = 0.05, consecutive: int = 3
) -> Optional[int]:
    """First step after which the parameter path stays inside `tol`.

    Requires the quiet run to persist for `consecutive` steps: one small update
    inside an otherwise noisy path is not stabilisation.
    """
    frame = convergence.sort_values("step")
    deltas = frame["param_delta"].to_numpy(dtype=float)
    steps = frame["step"].to_numpy()

    run = 0
    for index, delta in enumerate(deltas):
        if np.isnan(delta):
            continue
        if delta <= tol:
            run += 1
            if run >= consecutive:
                return int(steps[index - consecutive + 1])
        else:
            run = 0
    return None


def ranking_stability(
    tape: MarketTape,
    trajectory: Sequence[ChoiceObservation],
    sign: str = "free",
    prior: Tuple[float, float] = (0.0, 0.0),
    tau_threshold: float = 0.9,
) -> pd.DataFrame:
    """Agreement between the ranking induced at each prefix and the final one."""
    ordered = sorted(trajectory, key=lambda o: o.step)
    final = fit_map(ordered, prior=prior, sign=sign)
    final_ranks = _ranks_for(tape, *final)

    rows = []
    for observation in ordered:
        step = observation.step
        evidence = [o for o in ordered if o.step < step]
        lam, gam = fit_map(evidence, prior=prior, sign=sign)
        tau, top1 = _mean_tau(_ranks_for(tape, lam, gam), final_ranks)
        rows.append({
            "step": step,
            "n_evidence": len(evidence),
            "tau_vs_final": tau,
            "top1_vs_final": top1,
            "stable": tau >= tau_threshold,
        })
    return pd.DataFrame(rows)


def cohort_stabilisation(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Dict[str, Tuple[float, float]],
    sign: str = "free",
    tol: float = 0.05,
    tau_threshold: float = 0.9,
    consecutive: int = 3,
) -> pd.DataFrame:
    """How many observed steps each user needs before their estimates settle."""
    from .identification import prefix_convergence

    rows = []
    for user, trajectory in trajectories.items():
        prior = priors.get(user, (0.0, 0.0))
        convergence = prefix_convergence(trajectory, sign=sign, prior=prior)
        stability = ranking_stability(tape, trajectory, sign=sign, prior=prior,
                                      tau_threshold=tau_threshold)

        rank_step: Optional[int] = None
        run = 0
        for _, row in stability.iterrows():
            if bool(row["stable"]):
                run += 1
                if run >= consecutive:
                    rank_step = int(row["step"]) - consecutive + 1
                    break
            else:
                run = 0

        rows.append({
            "user": user,
            "sign": sign,
            "steps_to_param_stability": steps_to_stabilise(
                convergence, tol=tol, consecutive=consecutive),
            "steps_to_rank_stability": rank_step,
            "final_tau_vs_final": float(stability["tau_vs_final"].iloc[-1]),
        })
    return pd.DataFrame(rows)
