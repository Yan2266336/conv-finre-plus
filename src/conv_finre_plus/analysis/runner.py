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
from .loaders import load_results_tree
from .rq import (
    rq1_preference_recoverability,
    rq4_recommender_capability,
    rq5_history_ablation,
)
from .tables import write_table

KNOWN_RQS = ("rq1", "rq4", "rq5")


def _load_trajectories(cfg: AnalysisRunConfig):
    tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
    trajectories = {}
    for path in sorted(Path(cfg.trajectories_dir).glob("run_summary_*.json")):
        name = path.name.rsplit(" - ", 1)[-1].removesuffix(".json")
        summary = json.loads(path.read_text(encoding="utf-8"))
        trajectories[name] = build_trajectory(
            tape, summary["selections"], tape.tickers)
    return tape, trajectories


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

        (root / "report.md").write_text("\n".join(report), encoding="utf-8")
        (root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest
