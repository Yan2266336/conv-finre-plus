from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .schemas import UserCase


def _normalize_name(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value


def load_questionnaire_dataframe(questionnaire_excel_path: str) -> pd.DataFrame:
    return pd.read_excel(questionnaire_excel_path)


def load_summary_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_summary_files(summaries_dir: str) -> List[str]:
    paths = sorted(glob.glob(os.path.join(summaries_dir, "run_summary_*.json")))
    if not paths:
        raise FileNotFoundError(f"No run_summary_*.json files found in {summaries_dir}")
    return paths


def build_name_to_summary_map(summaries_dir: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for path in discover_summary_files(summaries_dir):
        base = os.path.basename(path)
        # expected pattern: "... - Name.json"
        if " - " in base:
            person = base.rsplit(" - ", 1)[-1].replace(".json", "")
            mapping[_normalize_name(person)] = path
    return mapping


def questionnaire_row_to_profile(row: pd.Series) -> Dict[str, Any]:
    profile = row.to_dict()
    return {str(k): v for k, v in profile.items()}


def build_user_cases(questionnaire_excel_path: str, summaries_dir: str) -> List[UserCase]:
    df = load_questionnaire_dataframe(questionnaire_excel_path)
    summary_map = build_name_to_summary_map(summaries_dir)

    cases: List[UserCase] = []
    for idx, row in df.iterrows():
        name = str(row["Name"]).strip()
        norm_name = _normalize_name(name)
        if norm_name not in summary_map:
            continue

        summary_path = summary_map[norm_name]
        run_summary = load_summary_json(summary_path)

        cases.append(
            UserCase(
                user_id=f"user_{idx:02d}",
                name=name,
                questionnaire=questionnaire_row_to_profile(row),
                run_summary_path=summary_path,
                run_summary=run_summary,
            )
        )
    return cases


def pick_best_market_source_summary(cases: List[UserCase]) -> UserCase:
    # Prefer the case with the most observations.
    scored = []
    for case in cases:
        obs = case.run_summary.get("observations", [])
        scored.append((len(obs), case))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        raise ValueError("No user cases available for market reconstruction.")
    return scored[0][1]


def select_cases(
    cases: List[UserCase],
    start_index: int = 0,
    limit: Optional[int] = None,
    user_name: Optional[str] = None,
) -> List[UserCase]:
    if user_name:
        filtered = [c for c in cases if c.name == user_name]
    else:
        filtered = cases[start_index:]
    if limit is not None:
        filtered = filtered[:limit]
    return filtered
