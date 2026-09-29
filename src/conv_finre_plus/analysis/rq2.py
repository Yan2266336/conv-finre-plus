"""RQ2: how closely agentic users reproduce the human participants (spec §5).

Replicates are averaged within a participant before anything is pooled, so
three runs never count as three people (manuscript §4).
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..common.preference import build_trajectory, fit_map
from ..common.references import build_reference_views
from .metrics_sim import (
    _risk_group, diversity_fidelity, outcome_fidelity, preference_fidelity, temporal_fidelity)
from .stats import benjamini_hochberg, clustered_bootstrap_ci, paired_permutation_test

SIGNS = ("free", "constrained")


def load_sim_runs(root: str | Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for meta_path in sorted(Path(root).glob("*/*/run_*/episode_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        row = {"harness": meta["harness"], "user_id": meta["user_id"],
               "run_idx": int(meta["run_idx"]), "status": meta.get("status"),
               "choices": None, "rets": None, "reasons": None}
        traj_path = meta_path.parent / "trajectory.json"
        if row["status"] == "complete" and traj_path.exists():
            sel = sorted(json.loads(traj_path.read_text(encoding="utf-8"))["selections"],
                         key=lambda s: int(s["step"]))
            row.update(choices=[s["asset"] for s in sel], rets=[float(s["ret"]) for s in sel],
                       reasons=[s.get("reason", "") for s in sel])
        rows.append(row)
    return pd.DataFrame(rows, columns=["harness", "user_id", "run_idx", "status",
                                       "choices", "rets", "reasons"])


def _complete(runs: pd.DataFrame) -> pd.DataFrame:
    return runs[runs["status"] == "complete"]


def human_from_participants(participants) -> Dict[str, Dict[str, list]]:
    return {p.user_id: {"choices": [s["asset"] for s in p.selections],
                        "rets": [float(s["ret"]) for s in p.selections]}
            for p in participants}


def switch_after_loss(choices: Sequence[str], rets: Sequence[float]) -> float:
    """Correlation between a pick's realised return and switching at the next
    step. Negative means switching after losses."""
    x = np.asarray(list(rets)[:-1], dtype=float)
    y = np.array([float(a != b) for a, b in zip(choices, list(choices)[1:])], dtype=float)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    if n < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def run_metrics(human: Dict[str, Dict[str, list]], runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in _complete(runs).itertuples():
        if r.user_id not in human:
            continue
        h = human[r.user_id]
        row = {"harness": r.harness, "user_id": r.user_id, "run_idx": r.run_idx}
        row.update(outcome_fidelity(h["choices"], r.choices))
        row.update(temporal_fidelity(h["choices"], r.choices, r.rets))
        row["loss_switch_human"] = switch_after_loss(h["choices"], h["rets"])
        row["loss_switch_sim"] = switch_after_loss(r.choices, r.rets)
        row["loss_switch_gap"] = abs(row["loss_switch_sim"] - row["loss_switch_human"])
        row["persistence_sim"] = 1.0 - row["switch_rate_sim"]
        rows.append(row)
    return pd.DataFrame(rows)


def per_user(run_frame: pd.DataFrame) -> pd.DataFrame:
    numeric = run_frame.drop(columns=["run_idx"]).groupby(["harness", "user_id"]).mean(
        numeric_only=True)
    return numeric.reset_index()


def self_consistency(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (harness, user), block in _complete(runs).groupby(["harness", "user_id"]):
        seqs = list(block["choices"])
        pairs = [np.mean([x == y for x, y in zip(a, b)]) for a, b in combinations(seqs, 2)]
        rows.append({"harness": harness, "user_id": user, "n_runs": len(seqs),
                     "self_consistency": float(np.mean(pairs)) if pairs else float("nan")})
    return pd.DataFrame(rows)


def fit_params(tape, choices: Sequence[str], sign: str) -> Tuple[float, float]:
    selections = [{"step": i + 1, "asset": c} for i, c in enumerate(choices)]
    return fit_map(build_trajectory(tape, selections, tape.tickers), sign=sign)


def preference_tables(tape, human, runs):
    human_params = {u: {s: fit_params(tape, h["choices"], s) for s in SIGNS}
                    for u, h in human.items()}
    user_rows, summary_rows = [], []
    for harness, block in _complete(runs).groupby("harness"):
        for sign in SIGNS:
            sim_mean: Dict[str, Tuple[float, float]] = {}
            for user, ub in block.groupby("user_id"):
                if user not in human_params:
                    continue
                fits = [fit_params(tape, c, sign) for c in ub["choices"]]
                lam, gam = float(np.mean([f[0] for f in fits])), float(np.mean([f[1] for f in fits]))
                sim_mean[user] = (lam, gam)
                hl, hg = human_params[user][sign]
                user_rows.append({"harness": harness, "sign": sign, "user_id": user,
                                  "lambda_human": hl, "gamma_human": hg,
                                  "lambda_sim": lam, "gamma_sim": gam,
                                  "param_mae": (abs(lam - hl) + abs(gam - hg)) / 2,
                                  "group_agree": float(_risk_group(hl, hg) == _risk_group(lam, gam))})
            if len(sim_mean) >= 2:
                summary_rows.append({"harness": harness, "sign": sign, **preference_fidelity(
                    {u: human_params[u][sign] for u in sim_mean}, sim_mean)})
    return pd.DataFrame(user_rows), pd.DataFrame(summary_rows), human_params


def diversity_table(human, runs) -> pd.DataFrame:
    rows = []
    human_by_user = {u: h["choices"] for u, h in human.items()}
    for (harness, run_idx), block in _complete(runs).groupby(["harness", "run_idx"]):
        sim_by_user = {r.user_id: r.choices for r in block.itertuples() if r.user_id in human}
        shared = {u: human_by_user[u] for u in sim_by_user}
        rows.append({"harness": harness, "run_idx": run_idx,
                     **diversity_fidelity(shared, sim_by_user)})
    return pd.DataFrame(rows)


def _ranks_by_step(tape, human_params) -> Dict[str, Dict[int, Dict[str, List[str]]]]:
    out = {}
    for user, params in human_params.items():
        lam_c, gam_c = params["constrained"]
        lam_f, gam_f = params["free"]
        out[user] = {}
        for step in range(1, tape.n_steps + 1):
            v = build_reference_views(tape.snapshot(step), tape.tickers, lam_c, gam_c, lam_f, gam_f)
            out[user][step] = {"utility": v.utility_rank, "momentum": v.momentum_rank,
                               "safety": v.safety_rank}
    return out


def bias_table(tape, human, runs, human_params) -> pd.DataFrame:
    from .rq import rq2_simulator_bias

    ranks = _ranks_by_step(tape, human_params)
    human_choices = {u: h["choices"] for u, h in human.items()}
    frames = []
    for run_idx, block in _complete(runs).groupby("run_idx"):
        sim = {}
        for r in block.itertuples():
            sim.setdefault(r.harness, {})[r.user_id] = r.choices
        frame = rq2_simulator_bias(human_choices, sim, ranks)["systematic_bias"]
        frame.insert(1, "run_idx", run_idx)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def baselines(human) -> pd.DataFrame:
    persist = [np.mean([a == b for a, b in zip(h["choices"][1:], h["choices"][:-1])])
               for h in human.values()]
    return pd.DataFrame([
        {"reference": "random choice", "choice_accuracy": 0.1},
        {"reference": "human repeats own previous choice (steps 2-23)",
         "choice_accuracy": float(np.mean(persist))},
    ])


def _ci(frame: pd.DataFrame, column: str) -> Tuple[float, float, float]:
    block = frame.dropna(subset=[column])
    if block.empty:
        return (float("nan"),) * 3
    return clustered_bootstrap_ci(block[column].to_numpy(), block["user_id"].to_numpy(),
                                  n_boot=2000, seed=0)


def main_table(user_frame, pref_user, diversity, consistency, runs) -> pd.DataFrame:
    rows = []
    for harness, block in user_frame.groupby("harness"):
        row: Dict[str, Any] = {"harness": harness}
        for col in ("choice_accuracy", "js_divergence", "switch_rate_gap", "dtw_distance",
                    "loss_switch_gap"):
            row[col], row[f"{col}_lo"], row[f"{col}_hi"] = _ci(block, col)
        pref = pref_user[(pref_user.harness == harness) & (pref_user.sign == "free")]
        row["param_mae_free"], row["param_mae_free_lo"], row["param_mae_free_hi"] = _ci(pref, "param_mae")
        div = diversity[diversity.harness == harness]
        row["diversity_ratio"] = float(div["variance_ratio"].mean()) if len(div) else float("nan")
        row["entropy_gap"] = float(div["entropy_gap"].mean()) if len(div) else float("nan")
        cons = consistency[consistency.harness == harness]
        row["self_consistency"] = float(cons["self_consistency"].mean()) if len(cons) else float("nan")
        row["n_users"] = int(block["user_id"].nunique())
        row["n_complete_runs"] = int(((runs.harness == harness) & (runs.status == "complete")).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_tests(user_frame, metrics=("choice_accuracy", "js_divergence",
                                        "switch_rate_gap")) -> pd.DataFrame:
    rows = []
    harnesses = sorted(user_frame["harness"].unique())
    for metric in metrics:
        block_rows = []
        for a, b in combinations(harnesses, 2):
            fa = user_frame[user_frame.harness == a].set_index("user_id")[metric]
            fb = user_frame[user_frame.harness == b].set_index("user_id")[metric]
            shared = sorted(set(fa.dropna().index) & set(fb.dropna().index))
            if len(shared) < 2:
                continue
            diff, p = paired_permutation_test(fa.loc[shared].to_numpy(), fb.loc[shared].to_numpy(),
                                              shared, n_perm=10000, seed=0)
            block_rows.append({"metric": metric, "a": a, "b": b, "diff": diff, "p": p,
                               "n_users": len(shared)})
        if block_rows:
            _, q = benjamini_hochberg([r["p"] for r in block_rows])
            for r, qv in zip(block_rows, q):
                r["q_bh"] = float(qv)
            rows += block_rows
    return pd.DataFrame(rows)


def covariates(tape, human, human_params, encoded: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for user, params in human_params.items():
        index = int(user.split("_")[1])
        experience = float(encoded.loc[index, "investment_experience"]) if index in encoded.index else float("nan")
        lam_c, gam_c = params["constrained"]
        agree = np.mean([
            build_reference_views(tape.snapshot(s + 1), tape.tickers, lam_c, gam_c,
                                  *params["free"]).utility_rank[0] == c
            for s, c in enumerate(human[user]["choices"])])
        rows.append({"user": user, "risk_group": _risk_group(*params["free"]),
                     "experience_level": "experienced" if experience >= 0.6 else "less_experienced",
                     "agrees_with_utility_rate": float(agree)})
    frame = pd.DataFrame(rows)
    median = frame["agrees_with_utility_rate"].median()
    frame["agrees_with_utility"] = np.where(frame["agrees_with_utility_rate"] >= median, "high", "low")
    return frame


def run_rq2(tape, participants, sim_root, encoded: Optional[pd.DataFrame] = None
            ) -> Dict[str, pd.DataFrame]:
    from .simulator_bias import stratified_fidelity

    human = human_from_participants(participants)
    runs = load_sim_runs(sim_root)
    retention = (runs.groupby(["harness", "status"]).size().rename("n").reset_index()
                 if len(runs) else pd.DataFrame(columns=["harness", "status", "n"]))
    per_run = run_metrics(human, runs)
    user_frame = per_user(per_run)
    pref_user, pref_summary, human_params = preference_tables(tape, human, runs)
    diversity = diversity_table(human, runs)
    consistency = self_consistency(runs)
    tables = {
        "main": main_table(user_frame, pref_user, diversity, consistency, runs),
        "retention": retention, "per_run": per_run, "per_user": user_frame,
        "preference": pref_summary, "preference_by_user": pref_user,
        "diversity": diversity, "bias": bias_table(tape, human, runs, human_params),
        "baselines": baselines(human), "self_consistency": consistency,
        "pairwise": pairwise_tests(user_frame),
    }
    if encoded is not None:
        cov = covariates(tape, human, human_params, encoded)
        strat = []
        for harness, block in user_frame.groupby("harness"):
            f = block.rename(columns={"user_id": "user"})[["user", "choice_accuracy"]]
            s = stratified_fidelity(f, cov, metric="choice_accuracy",
                                    strata=("risk_group", "experience_level", "agrees_with_utility"))
            s.insert(0, "harness", harness)
            strat.append(s)
        tables["stratified"] = pd.concat(strat, ignore_index=True) if strat else pd.DataFrame()
    return tables
