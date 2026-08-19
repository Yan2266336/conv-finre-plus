"""Research-question entry points (spec §7.4)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import pandas as pd

from ..common.market import MarketTape
from ..common.preference import ChoiceObservation, fit_map
from .augmentation import augmentation_gain, model_scores_by_user
from .identification import (
    cohort_identification,
    cross_user_separation,
    label_discriminativeness,
    prefix_convergence,
)
from .metrics_rec import score_frame
from .stats import clustered_bootstrap_ci
from .tables import pairwise_model_tests, summarise_by_model


def rq1_preference_recoverability(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, pd.DataFrame]:
    """How reliably can risk preferences be recovered, and how much history
    is needed before the estimates stabilise?"""
    out: Dict[str, pd.DataFrame] = {
        "cohort_constrained": cohort_identification(trajectories, sign="constrained"),
        "cohort_free": cohort_identification(trajectories, sign="free"),
    }

    separation_rows, discriminative_rows = [], []
    for sign in ("constrained", "free"):
        params = {u: fit_map(t, sign=sign) for u, t in trajectories.items()}
        separation_rows.append(
            {"sign": sign, **cross_user_separation(trajectories, params)})
        discriminative_rows.append(
            {"sign": sign, **label_discriminativeness(tape, tape.tickers, params)})
    out["separation"] = pd.DataFrame(separation_rows)
    out["discriminativeness"] = pd.DataFrame(discriminative_rows)

    convergence = []
    for user, trajectory in trajectories.items():
        frame = prefix_convergence(
            trajectory, sign="free", prior=(priors or {}).get(user, (0.0, 0.0)))
        frame["user"] = user
        convergence.append(frame)
    out["convergence"] = pd.concat(convergence, ignore_index=True)
    return out


def rq4_recommender_capability(
    frames_by_condition: Dict[str, pd.DataFrame],
    gain: str = "exp_k3",
    reference: str = "revealed",
    metric: str = "uNDCG",
    condition: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """How do the evaluated LLMs trade off utility alignment, behavioural
    imitation, momentum following and downside sensitivity?

    RQ4 measures capability under ONE evaluation condition. Pooling several
    would average a model's with-history and without-history behaviour into a
    single number and quietly fold RQ5's question into RQ4's answer, so a
    single condition must be named whenever more than one is supplied.
    """
    if condition is None:
        if len(frames_by_condition) != 1:
            raise ValueError(
                f"rq4 needs one condition; got {sorted(frames_by_condition)}. "
                "Pass condition=... to choose the primary one."
            )
        condition = next(iter(frames_by_condition))
    if condition not in frames_by_condition:
        raise ValueError(
            f"condition {condition!r} not among {sorted(frames_by_condition)}")

    from .metrics_rec import available_metrics

    frame = frames_by_condition[condition]
    scored = score_frame(frame, gain=gain, reference=reference)
    usable = available_metrics(
        frame["labels"].iloc[0] if len(frame) else {}, reference=reference)
    if metric not in usable:
        raise ValueError(
            f"metric {metric!r} is not supported by these labels; "
            f"available: {usable}"
        )
    return {
        "condition": condition,
        "scored": scored,
        "available_metrics": usable,
        "summary": summarise_by_model(scored, metrics=usable),
        "pairwise": pairwise_model_tests(scored, metric=metric),
    }


def rq5_history_ablation(
    frames_by_condition: Dict[str, pd.DataFrame],
    metric: str = "uNDCG",
    gain: str = "exp_k3",
    reference: str = "revealed",
    seed: int = 0,
) -> pd.DataFrame:
    """Do recommenders actually use longitudinal evidence?"""
    rows = []
    for condition, frame in frames_by_condition.items():
        scored = score_frame(frame, gain=gain, reference=reference)
        for model, block in scored.groupby("model"):
            mean, lo, hi = clustered_bootstrap_ci(
                block[metric].to_numpy(), block["user_id"].to_numpy(), seed=seed)
            rows.append({
                "model": model, "condition_name": condition, "metric": metric,
                "mean": mean, "lo": lo, "hi": hi,
                "valid_rate": float(block["perm_valid"].mean()),
                "n_users": int(block["user_id"].nunique()),
            })
    return pd.DataFrame(rows).sort_values(
        ["model", "condition_name"]).reset_index(drop=True)


def rq6_synthetic_augmentation(
    human_scored: pd.DataFrame,
    synth_scored: pd.DataFrame,
    h_values: Sequence[int],
    n_synth: int,
    metric: str = "uNDCG",
    n_repeats: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Can synthetic users reduce how much human data a stable conclusion needs?"""
    return augmentation_gain(
        model_scores_by_user(human_scored, metric=metric),
        model_scores_by_user(synth_scored, metric=metric),
        h_values=h_values, n_synth=n_synth, n_repeats=n_repeats, seed=seed,
    )


def robustness_across_conditions(
    frames_by_variant: Dict[str, pd.DataFrame],
    baseline_variant: str,
    metric: str = "uNDCG",
    gain: str = "exp_k3",
    reference: str = "revealed",
) -> pd.DataFrame:
    """Do the conclusions survive a reasonable change of utility definition?

    Covers spec §5.13 (utility-model robustness) and doubles for any other
    single-dimension sweep: score each variant's dataset, then compare its
    model ordering against the baseline variant's.
    """
    from .metrics_sim import benchmark_fidelity

    if baseline_variant not in frames_by_variant:
        raise ValueError(
            f"baseline variant {baseline_variant!r} not among the inputs "
            f"{sorted(frames_by_variant)}"
        )
    scores_by_variant = {
        name: score_frame(frame, gain=gain, reference=reference)
              .groupby("model")[metric].mean().to_dict()
        for name, frame in frames_by_variant.items()
    }

    rows = []
    for name, scores in scores_by_variant.items():
        if name == baseline_variant:
            continue
        rows.append({
            "variant": name, "baseline": baseline_variant,
            **benchmark_fidelity(scores_by_variant[baseline_variant], scores),
        })
    return pd.DataFrame(rows)


def rq2_simulator_fidelity(
    human_trajectories: Dict[str, Sequence[str]],
    sim_trajectories: Dict[str, Dict[str, Sequence[str]]],
    market_returns: Sequence[float],
) -> pd.DataFrame:
    """Table 3 fidelity levels, one row per (harness, user)."""
    from .metrics_sim import diversity_fidelity, outcome_fidelity, temporal_fidelity

    rows = []
    for harness, by_user in sim_trajectories.items():
        harness_rows = []
        for user, sim_choices in by_user.items():
            if user not in human_trajectories:
                continue
            human_choices = human_trajectories[user]
            row = {"harness": harness, "user": user}
            row.update(outcome_fidelity(human_choices, sim_choices))
            row.update(temporal_fidelity(human_choices, sim_choices, market_returns))
            harness_rows.append(row)

        diversity = diversity_fidelity(human_trajectories, by_user)
        for row in harness_rows:
            row.update(diversity)
        rows.extend(harness_rows)
    return pd.DataFrame(rows)


def rq3_generation_arch(
    single_agent_frame: pd.DataFrame,
    multi_agent_frame: pd.DataFrame,
    metric: str = "uNDCG",
    gain: str = "exp_k3",
    reference: str = "revealed",
) -> Dict[str, Any]:
    """Does multi-agent synthesis change the relative evaluation of models?"""
    from .metrics_sim import benchmark_fidelity

    single = score_frame(single_agent_frame, gain=gain, reference=reference)
    multi = score_frame(multi_agent_frame, gain=gain, reference=reference)
    return {
        "single_summary": summarise_by_model(single),
        "multi_summary": summarise_by_model(multi),
        "ranking_agreement": benchmark_fidelity(
            single.groupby("model")[metric].mean().to_dict(),
            multi.groupby("model")[metric].mean().to_dict()),
    }
