"""Pseudonyms for participants, and scrubbing of the questionnaire row.

The dialogue is a published artefact, so no real participant may be named in
it. Substitution happens before generation rather than afterwards: a model told
the real name writes it in forms a find-and-replace will miss -- shortened,
possessive, or misspelled -- and the name would still have travelled to the
provider.

The questionnaire row carries more than a name. It arrives with a submission
timestamp, a personal file link and the consent text, none of which describe an
investor, all of which identify one.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# Assigned by position, so a participant keeps the same pseudonym across runs
# and the two arms stay comparable. Deliberately unrelated to the real name:
# anything derived from it would leak what it is meant to hide.
PSEUDONYMS: List[str] = [
    "Alex", "Blair", "Casey", "Dana", "Elliot", "Frances", "Gale", "Harper",
    "Ira", "Jordan", "Kai", "Logan", "Marlow", "Noor", "Oakley", "Parker",
    "Quinn", "Reese", "Sasha", "Tam", "Umi", "Vega", "Wren", "Xen", "Yuri",
    "Zephyr", "Ari", "Bex", "Cleo", "Devin", "Ellis", "Fen", "Greer", "Hollis",
    "Indigo", "Jules", "Kerry", "Lior", "Milan", "Nico", "Orly", "Paz",
    "Rowan", "Shai", "Toby", "Ues", "Vail", "Wynn", "Yale", "Zia",
]

# Dropped outright: they name a person or a submission, not an investor.
_DROP_EXACT = {"name", "timestamp", "email", "email address", "full name"}
_DROP_SUBSTRING = ("consent question", "i have read the information")
_URL = re.compile(r"https?://", re.I)


def pseudonym_for(index: int) -> str:
    """Stable pseudonym for participant `index`."""
    if index < 0:
        raise ValueError(f"participant index must be non-negative, got {index}")
    if index >= len(PSEUDONYMS):
        raise ValueError(
            f"only {len(PSEUDONYMS)} pseudonyms are defined but participant "
            f"{index} was asked for; extend PSEUDONYMS rather than reusing one"
        )
    return PSEUDONYMS[index]


def scrub_profile(profile: Dict[str, Any], pseudonym: str) -> Dict[str, Any]:
    """The questionnaire row with identifying fields removed.

    Values holding a URL go too: the survey collected personal file links, and
    a link identifies its owner as surely as a name does.
    """
    out: Dict[str, Any] = {}
    for key, value in profile.items():
        label = str(key).strip().lower()
        if label in _DROP_EXACT:
            continue
        if any(marker in label for marker in _DROP_SUBSTRING):
            continue
        if _URL.search(str(value)):
            continue
        out[str(key)] = value
    out["Name"] = pseudonym
    return out


def build_map(real_names: Iterable[str]) -> Dict[str, str]:
    """user_id -> {real, pseudonym}, in participant order."""
    return {
        f"User_{i}": {"real": name, "pseudonym": pseudonym_for(i)}
        for i, name in enumerate(real_names)
    }


def write_map(mapping: Dict[str, Any], path: str) -> None:
    """Save the mapping where the real names live, never beside the outputs.

    The whole point of the substitution is that outputs can be published; a key
    sitting next to them would undo it.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(mapping, indent=2, ensure_ascii=False))


def contains_any_name(text: str, names: Iterable[str]) -> Optional[str]:
    """The first real name appearing in `text`, matching parts as well.

    Given 'Xueqing Peng' this also catches a lone 'Xueqing', which is how a
    model actually addresses someone.
    """
    for full in names:
        parts = [p for p in re.split(r"\s+", str(full)) if len(p) > 1]
        if not parts:
            continue
        if re.search(r"\b(" + "|".join(map(re.escape, parts)) + r")\b", text):
            return full
    return None
