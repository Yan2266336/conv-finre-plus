"""Aggregate scored records into reportable tables (spec §7.6, §7.8)."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from .stats import (
    benjamini_hochberg,
    clustered_bootstrap_ci,
    cohens_d,
    paired_permutation_test,
)

DEFAULT_METRICS = (
    "uNDCG", "MRR", "HR@1", "HR@3", "NUR", "PUA",
    "TopK_EU@1", "TopK_EU@3", "EAS_utility", "EAS_momentum", "EAS_safety",
)


def summarise_by_model(
    scored: pd.DataFrame,
    metrics: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    chosen = [m for m in (metrics or DEFAULT_METRICS) if m in scored.columns]
    rows: List[dict] = []
    for model, block in scored.groupby("model"):
        row = {
            "model": model,
            "n_records": int(len(block)),
            "n_users": int(block["user_id"].nunique()),
            "valid_rate": float(block["perm_valid"].mean()),
        }
        for metric in chosen:
            mean, lo, hi = clustered_bootstrap_ci(
                block[metric].to_numpy(), block["user_id"].to_numpy(),
                n_boot=n_boot, seed=seed)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_lo"] = lo
            row[f"{metric}_hi"] = hi
        rows.append(row)

    frame = pd.DataFrame(rows)
    if chosen and not frame.empty:
        ascending = chosen[0] == "NUR"      # lower is better for regret
        frame = frame.sort_values(f"{chosen[0]}_mean", ascending=ascending)
    return frame.reset_index(drop=True)


def pairwise_model_tests(
    scored: pd.DataFrame,
    metric: str,
    alpha: float = 0.05,
    n_perm: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    per_user = scored.groupby(["model", "user_id"])[metric].mean().unstack("model")
    models = sorted(per_user.columns)

    rows: List[dict] = []
    for a, b in combinations(models, 2):
        block = per_user[[a, b]].dropna()
        if len(block) < 2:
            continue
        diff, p = paired_permutation_test(
            block[a].to_numpy(), block[b].to_numpy(),
            block.index.to_numpy(), n_perm=n_perm, seed=seed)
        rows.append({
            "model_a": a, "model_b": b,
            "mean_a": float(block[a].mean()), "mean_b": float(block[b].mean()),
            "mean_diff": diff, "p_value": p,
            "cohens_d": cohens_d(block[a].to_numpy(), block[b].to_numpy()),
            "n_users": int(len(block)),
        })

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    rejected, qvalues = benjamini_hochberg(frame["p_value"].to_numpy(), alpha=alpha)
    frame["q_value"] = qvalues
    frame["significant"] = rejected
    return frame.sort_values("p_value").reset_index(drop=True)


def write_table(
    frame: pd.DataFrame, path: str | Path, caption: str = "", label: str = ""
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)

    rounded = frame.copy()
    for column in rounded.columns:
        if pd.api.types.is_float_dtype(rounded[column]):
            rounded[column] = rounded[column].round(4)
    latex = (
        "\\begin{table}[t]\n\\centering\n"
        + (f"\\caption{{{caption}}}\n" if caption else "")
        + (f"\\label{{{label}}}\n" if label else "")
        + rounded.to_latex(index=False, escape=True)
        + "\\end{table}\n"
    )
    path.with_suffix(".tex").write_text(latex, encoding="utf-8")
