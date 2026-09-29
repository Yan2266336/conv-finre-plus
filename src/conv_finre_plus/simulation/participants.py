"""Who each simulated investor is: questionnaire answers plus the human anchor."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..common.pseudonyms import scrub_profile
from ..common.questionnaire import load_questionnaire, normalize_name, profile_dict
from ..common.trajectory_files import discover_trajectories
from .platform_data import N_STEPS

# Survey plumbing, not a description of the investor.
_SKIP_SUBSTRINGS = ("summary file", "upload")
_EMPTY_COLUMN = re.compile(r"column \d+")


@dataclass(frozen=True)
class Participant:
    user_id: str
    persona: List[Tuple[str, str]]
    selections: List[Dict[str, Any]]


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""


def persona_from_row(row: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The answered questions, in survey order, without anything identifying."""
    out: List[Tuple[str, str]] = []
    for question, answer in scrub_profile(row, pseudonym="").items():
        label = " ".join(str(question).split())
        lowered = label.lower()
        if label == "Name" or _EMPTY_COLUMN.fullmatch(lowered):
            continue
        if any(marker in lowered for marker in _SKIP_SUBSTRINGS):
            continue
        if _blank(answer):
            continue
        out.append((label, " ".join(str(answer).split())))
    return out


def load_participants(questionnaire_path: str | Path,
                      trajectories_dir: str | Path) -> List[Participant]:
    """User_i is questionnaire row i, as everywhere else in the project."""
    frame = load_questionnaire(questionnaire_path)
    paths = discover_trajectories(str(trajectories_dir))
    people: List[Participant] = []
    for index, row in frame.iterrows():
        key = normalize_name(str(row.get("Name", "")))
        if key not in paths:
            continue
        summary = json.loads(Path(paths[key]).read_text(encoding="utf-8"))
        selections = sorted(
            (s for s in summary["selections"] if int(s["step"]) <= N_STEPS),
            key=lambda s: int(s["step"]))
        people.append(Participant(
            user_id=f"User_{index}",
            persona=persona_from_row(profile_dict(row)),
            selections=selections))
    return people
