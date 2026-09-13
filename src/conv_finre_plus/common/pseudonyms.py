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
from functools import lru_cache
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


def _participant_index(user_id: str) -> tuple:
    digits = user_id.rsplit("_", 1)[-1]
    return (0, int(digits)) if digits.isdigit() else (1, user_id)


def write_map(mapping: Dict[str, Any], path: str) -> None:
    """Merge this run's people into the register, where the real names live.

    Never beside the outputs: the whole point of the substitution is that
    outputs can be published, and a key sitting next to them would undo it.

    Merged rather than replaced, because the register is what the publication
    check reads to refuse anything naming a participant, and it is written by
    every run -- including a two-person trial. Replacing it would leave the
    check looking for two names out of forty-two and reporting a pass, which is
    worse than no check at all.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    known: Dict[str, Any] = {}
    if target.is_file():
        try:
            known = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{target} is not readable JSON ({error}); refusing to "
                "overwrite it, because doing so would drop the names it holds "
                "without anyone noticing"
            ) from error
    known.update(mapping)
    ordered = {k: known[k] for k in sorted(known, key=_participant_index)}
    target.write_text(json.dumps(ordered, indent=2, ensure_ascii=False))


def read_map_names(path: str | Path) -> List[str]:
    """The real names the pseudonyms stand for, if the map is on this machine.

    A relative path is read from the project root rather than the working
    directory: a check that quietly finds no map is a check that passes
    everything, and both publishers -- datasets and results -- depend on this
    one returning the whole cohort.
    """
    from multi_llm_finre.env import project_root

    file = Path(path)
    if not file.is_absolute():
        file = project_root() / file
    if not file.exists():
        return []
    mapping = json.loads(file.read_text(encoding="utf-8"))
    return [v.get("real", "") for v in mapping.values()
            if isinstance(v, dict) and v.get("real")]


_WORD_LISTS = ("/usr/share/dict/words", "/usr/dict/words")
_MIN_LONE_PART = 4


@lru_cache(maxsize=1)
def _english_words() -> frozenset:
    """Lowercase words of the system dictionary, for telling a name from prose."""
    for path in _WORD_LISTS:
        try:
            with open(path, encoding="utf-8", errors="ignore") as handle:
                return frozenset(w.strip().lower() for w in handle if w.strip())
        except OSError:
            continue
    return frozenset()


def distinctive_parts(full: str) -> List[str]:
    """The pieces of a name that, alone, are evidence the person was named.

    Not every piece is. Split a name whose surname is also an ordinary word --
    'Nadia Will', say -- and match either half, and every 'will' in a model's
    prose reads as that person. That is not hypothetical: one such match in 966
    records blocked the upload of a finished run, for a name never present.

    A piece counts only if it is long enough to be a name rather than a
    syllable, and is not an ordinary English word. Short or everyday surnames
    are therefore only ever matched as part of the full name, which is the form
    a leak would actually take: the pseudonym substitution replaces the whole
    name, so a piece on its own never reaches a model.
    """
    words = _english_words()
    out = []
    for part in re.split(r"\s+", str(full)):
        if len(part) < _MIN_LONE_PART:
            continue
        if part.lower() in words:
            continue
        out.append(part)
    return out


def contains_any_name(text: str, names: Iterable[str]) -> Optional[str]:
    """The first real name appearing in `text`.

    The whole name always counts; a single piece of it counts only when that
    piece is distinctive -- see `distinctive_parts`. Matching is
    case-sensitive, because a name is capitalised and prose is not.
    """
    for full in names:
        full = str(full).strip()
        if not full:
            continue
        candidates = [full] + distinctive_parts(full)
        pattern = r"\b(" + "|".join(map(re.escape, candidates)) + r")\b"
        if re.search(pattern, text):
            return full
    return None
