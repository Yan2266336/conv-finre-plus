"""Research-question entry points (spec §7.4)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    risk_scores: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, pd.DataFrame]:
    """How reliably can risk preferences be recovered, how do the four
    estimation protocols compare, do they agree with the questionnaire, and how
    much history is needed before the estimates settle? (spec §5.5)"""
    from .recoverability import (
        cohort_stabilisation,
        protocol_comparison,
        protocol_label_agreement,
        questionnaire_calibration,
        questionnaire_calibration_bins,
    )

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

    resolved_priors = priors or {u: (0.0, 0.0) for u in trajectories}

    convergence = []
    for user, trajectory in trajectories.items():
        frame = prefix_convergence(
            trajectory, sign="free", prior=resolved_priors.get(user, (0.0, 0.0)))
        frame["user"] = user
        convergence.append(frame)
    out["convergence"] = pd.concat(convergence, ignore_index=True)

    out["protocol_comparison"] = protocol_comparison(
        tape, trajectories, resolved_priors)
    out["protocol_label_agreement"] = protocol_label_agreement(
        tape, trajectories, resolved_priors)
    out["stabilisation"] = cohort_stabilisation(
        tape, trajectories, resolved_priors)

    if risk_scores:
        fitted = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
        out["questionnaire_calibration"] = pd.DataFrame(
            [questionnaire_calibration(risk_scores, fitted)])
        out["calibration_bins"] = questionnaire_calibration_bins(
            risk_scores, fitted)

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


def rq2_simulator_bias(
    human_choices_by_user: Dict[str, Sequence[str]],
    sim_choices_by_user: Dict[str, Dict[str, Sequence[str]]],
    ranks_by_step_by_user: Dict[str, Dict[int, Dict[str, List[str]]]],
    covariates: Optional[pd.DataFrame] = None,
    fidelity: Optional[pd.DataFrame] = None,
    metric: str = "choice_accuracy",
) -> Dict[str, pd.DataFrame]:
    """Systematic simulator bias plus error stratification (spec §5.6)."""
    from .simulator_bias import stratified_fidelity, systematic_bias

    out: Dict[str, pd.DataFrame] = {}
    bias_rows = []
    for harness, by_user in sim_choices_by_user.items():
        frame = systematic_bias(human_choices_by_user, by_user,
                                ranks_by_step_by_user)
        frame.insert(0, "harness", harness)
        bias_rows.append(frame)
    out["systematic_bias"] = (pd.concat(bias_rows, ignore_index=True)
                              if bias_rows else pd.DataFrame())

    if covariates is not None and fidelity is not None:
        out["stratified_fidelity"] = stratified_fidelity(
            fidelity, covariates, metric=metric)
    return out


def rq3_dialogue_statistics(
    single_texts_by_id: Dict[str, str],
    multi_texts_by_id: Dict[str, str],
    snapshots_by_id: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Density, diversity and factuality of the two generation arms (§5.7)."""
    from .dialogue_stats import arm_comparison

    return arm_comparison(single_texts_by_id, multi_texts_by_id, snapshots_by_id)


def rq5_counterfactual(
    frames_by_intervention: Dict[str, pd.DataFrame],
    baseline_frame: pd.DataFrame,
    tape: MarketTape,
    k: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Directional consistency of counterfactual interventions (spec §5.9)."""
    from .counterfactual_analysis import directional_consistency, intervention_shift

    shifts, consistency = [], []
    for intervention, frame in frames_by_intervention.items():
        shift = intervention_shift(baseline_frame, frame, tape, k=k)
        if not shift.empty:
            shift.insert(0, "intervention", intervention)
            shifts.append(shift)
            consistency.append(directional_consistency(shift, intervention))

    return {
        "shifts": pd.concat(shifts, ignore_index=True) if shifts else pd.DataFrame(),
        "consistency": (pd.concat(consistency, ignore_index=True)
                        if consistency else pd.DataFrame()),
    }


def robustness_signal_dependence(
    frames_by_condition: Dict[str, pd.DataFrame],
    tape: MarketTape,
    params: Dict[str, Tuple[float, float]],
    condition: Optional[str] = None,
    reference: str = "revealed",
    gain: str = "exp_k3",
    metric: str = "uNDCG",
    include_controls: bool = True,
    user_id_map: Optional[Dict[str, str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Does a model's utility alignment survive when momentum stops being a
    shortcut? (spec §4.2, §5.12)

    ``user_id_map`` renames the parameter keys onto whatever the harness output
    uses -- trajectories are keyed by participant name, harness records by
    ``User_i`` -- so pass it whenever those namespaces differ.

    Adds the synthetic controls by default: a slope is only interpretable next
    to a perfect tracker (slope 0) and a pure momentum chaser (slope high).
    """
    from .signal_dependence import (
        reference_ranker_scores,
        signal_dependence,
        step_market_profile,
        utility_momentum_agreement,
    )

    if condition is None:
        if len(frames_by_condition) != 1:
            raise ValueError(
                f"robustness_signal_dependence needs one condition; got "
                f"{sorted(frames_by_condition)}. Pass condition=... to choose."
            )
        condition = next(iter(frames_by_condition))
    if condition not in frames_by_condition:
        raise ValueError(
            f"condition {condition!r} not among {sorted(frames_by_condition)}")

    if user_id_map:
        missing = sorted(set(user_id_map) - set(params))
        if missing:
            raise ValueError(f"user_id_map names unknown users: {missing[:5]}")
        params = {user_id_map.get(u, u): p for u, p in params.items()}

    scored = score_frame(frames_by_condition[condition], gain=gain,
                         reference=reference)
    if include_controls:
        controls = [reference_ranker_scores(tape, params, ranker,
                                            reference=reference, gain=gain)
                    for ranker in ("oracle_reference", "pure_momentum", "random")]
        scored = pd.concat([scored] + controls, ignore_index=True)

    agreement = utility_momentum_agreement(tape, params, reference=reference)
    return {
        "condition": condition,
        "market_profile": step_market_profile(tape),
        "agreement": agreement,
        "dependence": signal_dependence(scored, agreement, metric=metric),
    }
