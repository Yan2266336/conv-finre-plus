"""Config -> analyses -> tables, figures and a report."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")

import pandas as pd

from ..common.cache import content_hash
from ..common.config import AnalysisRunConfig
from ..common.market import build_tape_from_raw_json
from ..common.preference import build_trajectory
from . import figures
from ..common.preference import fit_loo_population_priors
from ..common.trajectory_files import participant_name
from .loaders import load_results_tree
from .signal_dependence import personalisation_curve
from .rq import (
    robustness_signal_dependence,
    rq1_preference_recoverability,
    rq4_recommender_capability,
    rq5_history_ablation,
)
from .tables import write_table

KNOWN_RQS = ("rq1", "rq2", "rq4", "rq5", "signal_dependence")


def _participant_id_map(cfg: AnalysisRunConfig, trajectories) -> Dict[str, str]:
    """Trajectories are keyed by participant name, harness records by User_i.

    Joining the two without this mapping silently drops every evaluated model
    while the synthetic controls still join, so the mapping is built explicitly
    and its coverage is reported.
    """
    from ..common.questionnaire import load_questionnaire, normalize_name

    frame = load_questionnaire(cfg.questionnaire_path)
    mapping: Dict[str, str] = {}
    for index, row in frame.iterrows():
        name = normalize_name(row.get("Name", ""))
        for user in trajectories:
            if normalize_name(user) == name:
                mapping[user] = f"User_{index}"
    return mapping


def _load_trajectories(cfg: AnalysisRunConfig):
    tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
    trajectories = {}
    for path in sorted(Path(cfg.trajectories_dir).glob("run_summary_*.json")):
        name = participant_name(path.name)
        if name is None:
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        trajectories[name] = build_trajectory(
            tape, summary["selections"], tape.tickers)
    return tape, trajectories


def rq2_report_lines(main: pd.DataFrame) -> List[str]:
    """The report's RQ2 section, one line per harness of run_rq2's main table."""
    lines = ["## RQ2 agentic-user fidelity", ""]
    for row in main.itertuples():
        lines.append(
            f"- {row.harness}: choice accuracy {row.choice_accuracy:.3f} "
            f"[{row.choice_accuracy_lo:.3f}, {row.choice_accuracy_hi:.3f}], "
            f"JSD {row.js_divergence:.3f}, parameter MAE {row.param_mae_free:.3f}, "
            f"switching gap {row.switch_rate_gap:.3f}, "
            f"diversity ratio {row.diversity_ratio:.2f} "
            f"({row.n_users} users, {row.n_complete_runs} runs)")
    lines.append("")
    return lines


class AnalysisRunner:
    def __init__(self, cfg: AnalysisRunConfig) -> None:
        self.cfg = cfg

    def run(self) -> Dict[str, Any]:
        cfg = self.cfg
        unknown = [r for r in cfg.rqs if r not in KNOWN_RQS]
        if unknown:
            raise ValueError(
                f"unknown research question(s) {unknown}; expected {list(KNOWN_RQS)}")

        root = Path(cfg.output_dir) / cfg.run_name
        tables_dir, figures_dir = root / "tables", root / "figures"
        tables_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        report: List[str] = [f"# {cfg.run_name}", ""]
        manifest: Dict[str, Any] = {
            "run_name": cfg.run_name,
            "config_fingerprint": content_hash(cfg.model_dump()),
            "rqs_run": list(cfg.rqs),
            "gain": cfg.gain,
            "reference": cfg.reference,
            "files": [],
        }

        def emit_table(frame: pd.DataFrame, name: str, caption: str) -> None:
            write_table(frame, tables_dir / f"{name}.csv", caption=caption,
                        label=f"tab:{name}")
            manifest["files"].append(f"tables/{name}.csv")

        frames = {
            name: load_results_tree(path, name, models=cfg.models)
            for name, path in cfg.harness_roots.items()
        }

        if "rq1" in cfg.rqs:
            tape, trajectories = _load_trajectories(cfg)

            risk_scores = None
            if cfg.risk_scores_from_questionnaire:
                from ..common.questionnaire import (
                    encode_risk_features, load_questionnaire,
                )
                encoded = encode_risk_features(
                    load_questionnaire(cfg.questionnaire_path))
                risk_scores = {
                    user: {k: float(v) for k, v in encoded.iloc[index].items()}
                    for index, user in enumerate(sorted(trajectories))
                    if index < len(encoded)
                }

            result = rq1_preference_recoverability(
                tape, trajectories, risk_scores=risk_scores)
            for key, frame in result.items():
                emit_table(frame, f"rq1_{key}", f"RQ1 {key.replace('_', ' ')}")

            figures.convergence_plot(
                result["convergence"], figures_dir / "rq1_convergence.png")
            manifest["files"].append("figures/rq1_convergence.png")

            constrained = result["cohort_constrained"]
            free = result["cohort_free"]
            report += [
                "## RQ1 preference recoverability", "",
                f"- degenerate users: {int(constrained['degenerate'].sum())}/"
                f"{len(constrained)} constrained, "
                f"{int(free['degenerate'].sum())}/{len(free)} sign-free",
                f"- mean cross-user tau: "
                + ", ".join(
                    f"{r['sign']}={r['mean_cross_user_tau']:.3f}"
                    for _, r in result["discriminativeness"].iterrows()),
                f"- own-parameters-fit-own-trajectory: "
                + ", ".join(
                    f"{r['sign']}={r['diagonal_best_rate']:.2f}"
                    for _, r in result["separation"].iterrows()),
            ]

            settled = result["stabilisation"]["steps_to_rank_stability"].dropna()
            report.append(
                "- steps until the induced ranking stabilises: "
                + (f"median {int(settled.median())} over {len(settled)}/"
                   f"{len(result['stabilisation'])} users"
                   if len(settled) else "no user stabilised within the horizon")
            )
            if "questionnaire_calibration" in result:
                calibration = result["questionnaire_calibration"].iloc[0]
                report.append(
                    "- questionnaire vs behavioural aversion: "
                    f"Spearman {calibration['spearman_aversion']:.3f}, "
                    f"calibration slope {calibration['calibration_slope']:.3f}, "
                    f"R2 {calibration['r_squared']:.3f}, "
                    f"risk-group agreement {calibration['risk_group_agreement']:.2f}"
                )
            report.append("")

        if "rq2" in cfg.rqs:
            if not cfg.simulation_root:
                raise ValueError("rq2 needs simulation_root (the episodes directory)")
            from ..common.questionnaire import encode_risk_features, load_questionnaire
            from ..simulation.participants import load_participants
            from .rq2 import load_sim_runs, run_rq2

            tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
            people = load_participants(cfg.questionnaire_path, cfg.trajectories_dir)
            encoded = encode_risk_features(load_questionnaire(cfg.questionnaire_path))
            tables = run_rq2(tape, people, cfg.simulation_root, encoded=encoded)
            if cfg.platform_market_path:
                from ..simulation.platform_data import load_platform_market
                from .rq2_language import numeric_grounding

                runs = load_sim_runs(cfg.simulation_root)
                tables["numeric_grounding"] = numeric_grounding(
                    load_platform_market(cfg.platform_market_path), runs)
                if cfg.rq2_judge:
                    from multi_llm_finre.env import load_dotenv_file

                    from .rq2_language import deepseek_complete, profile_consistency

                    load_dotenv_file()
                    personas = {p.user_id: "\n".join(f"- {q}: {a}" for q, a in p.persona)
                                for p in people}
                    tables["profile_consistency"] = profile_consistency(
                        runs, personas, deepseek_complete(),
                        cache_path=root / "rq2_judge_cache.jsonl", control=True)
            for name, frame in tables.items():
                emit_table(frame, f"rq2_{name}", f"RQ2 {name.replace('_', ' ')}")
            report += rq2_report_lines(tables["main"])

        if "rq4" in cfg.rqs:
            if not frames:
                raise ValueError("rq4 needs at least one entry in harness_roots")
            result = rq4_recommender_capability(
                frames, gain=cfg.gain, reference=cfg.reference,
                metric=cfg.metric, condition=cfg.primary_condition)
            emit_table(result["summary"], "rq4_summary",
                       "RQ4 recommender capability")
            emit_table(result["pairwise"], "rq4_pairwise",
                       "RQ4 pairwise model comparisons (BH-FDR corrected)")

            # One roster-wide colour map keeps a model's colour identical
            # across every figure in the run.
            colours = figures.build_colour_map(result["scored"]["model"].unique())
            figures.model_comparison_bars(
                result["summary"], metric=cfg.metric,
                path=figures_dir / "rq4_model_comparison.png")
            valid_by_model = result["scored"].groupby("model")["perm_valid"].mean()
            excluded = sorted(valid_by_model[valid_by_model <= 0.0].index)
            figures.learning_curve(
                result["scored"], metric=cfg.metric, colour_map=colours,
                min_valid_rate=1e-9,
                path=figures_dir / "rq4_learning_curve.png")
            manifest["excluded_from_learning_curve"] = excluded
            manifest["files"] += ["figures/rq4_model_comparison.png",
                                  "figures/rq4_learning_curve.png"]

            valid = result["scored"].groupby("model")["perm_valid"].mean()
            manifest["valid_rate_by_model"] = {
                str(k): float(v) for k, v in valid.items()}

            from .metrics_rec import SCORE_DEPENDENT_METRICS

            unavailable = [m for m in SCORE_DEPENDENT_METRICS
                           if m not in result["available_metrics"]]
            manifest["rq4_condition"] = result["condition"]
            manifest["unavailable_metrics"] = unavailable

            best = result["summary"].iloc[0]
            report += [
                "## RQ4 recommender capability", "",
                f"- condition: `{result['condition']}`",
                f"- models evaluated: {len(result['summary'])}",
                f"- best {cfg.metric}: {best['model']} = "
                f"{best[f'{cfg.metric}_mean']:.4f} "
                f"[{best[f'{cfg.metric}_lo']:.4f}, {best[f'{cfg.metric}_hi']:.4f}]",
                f"- significant pairs after FDR: "
                f"{int(result['pairwise']['significant'].sum())}/"
                f"{len(result['pairwise'])}",
            ]
            if excluded:
                report += [
                    f"- learning curve excludes {', '.join(excluded)} "
                    "(no valid responses, so no curve to plot); the failure is "
                    "reported in the summary table and bar chart",
                ]
            if unavailable:
                report += [
                    f"- **not reported**: {', '.join(unavailable)} need per-ticker "
                    "utility scores, which these labels do not carry; rebuild the "
                    "dataset with the phase-2 builder to enable them",
                ]
            report.append("")

        if "rq5" in cfg.rqs:
            if len(frames) < 2:
                raise ValueError("rq5 needs at least two entries in harness_roots")
            table = rq5_history_ablation(
                frames, metric=cfg.metric, gain=cfg.gain,
                reference=cfg.reference, seed=cfg.seed)
            emit_table(table, "rq5_history_ablation", "RQ5 history ablation")

            figures.history_ablation_plot(
                table, figures_dir / "rq5_history_ablation.png")
            manifest["files"].append("figures/rq5_history_ablation.png")

            pivot = table.pivot(index="model", columns="condition_name",
                               values="mean")
            report += ["## RQ5 longitudinal personalization", "",
                       "```", pivot.round(4).to_string(), "```", ""]

        if "signal_dependence" in cfg.rqs:
            if not frames:
                raise ValueError(
                    "signal_dependence needs at least one entry in harness_roots")
            from ..common.preference import fit_map

            tape, trajectories = _load_trajectories(cfg)
            params = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
            mapping = _participant_id_map(cfg, trajectories)
            manifest["id_map_coverage"] = f"{len(mapping)}/{len(trajectories)}"

            result = robustness_signal_dependence(
                frames, tape, params, condition=cfg.primary_condition,
                reference=cfg.reference, gain=cfg.gain, metric=cfg.metric,
                user_id_map=mapping or None)

            emit_table(result["market_profile"], "signal_market_profile",
                       "Per-step market characteristics")
            emit_table(result["agreement"], "signal_agreement",
                       "Per-step reference-vs-momentum agreement")
            emit_table(result["dependence"], "signal_dependence",
                       "Dependence of each model's score on momentum agreement")

            figures.signal_dependence_plot(
                result["dependence"], path=figures_dir / "signal_dependence.png")
            manifest["files"].append("figures/signal_dependence.png")

            curve = personalisation_curve(
                tape, trajectories,
                fit_loo_population_priors(params) if len(params) >= 2
                else {u: (0.0, 0.0) for u in params})
            emit_table(curve, "signal_personalisation_curve",
                       "Cross-user label agreement against accumulated evidence")
            figures.personalisation_curve_plot(
                curve, path=figures_dir / "personalisation_curve.png")
            manifest["files"].append("figures/personalisation_curve.png")

            agreement_by_step = result["agreement"].groupby(
                "step")["tau_reference_vs_momentum"].mean()
            dependent = result["dependence"][
                result["dependence"]["depends_on_momentum"]]
            report += [
                "## Signal dependence (spec 4.2 / 5.12)", "",
                f"- condition: `{result['condition']}`",
                f"- reference-vs-momentum agreement across steps: "
                f"{agreement_by_step.min():.3f} to {agreement_by_step.max():.3f}",
                f"- models whose alignment depends on that agreement: "
                f"{len(dependent)}/{len(result['dependence'])}"
                + (f" ({', '.join(dependent['model'].tolist()[:4])})"
                   if len(dependent) else ""),
                f"- step-1 cross-user label agreement: "
                f"{curve['cross_user_tau'].iloc[0]:.3f}; "
                f"mean over later steps: {curve['cross_user_tau'].iloc[1:].mean():.3f}",
                "",
            ]

        (root / "report.md").write_text("\n".join(report), encoding="utf-8")
        (root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest
