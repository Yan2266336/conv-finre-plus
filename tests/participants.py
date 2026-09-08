"""Naming a participant in a test without writing their name down.

Several tests pin numbers that only exist for one person -- a fitted lambda, a
degenerate MLE -- so they have to say which person. The trajectory files are
named after the participant, so the test needs the real name to find the file;
what it must not do is carry that name in its source, where it would be
committed and published along with the finding attached to it.

The name comes from the pseudonym map instead, which lives beside the raw data
and is gitignored. A checkout without that map skips these tests rather than
failing: it has no trajectories to read either.
"""
from __future__ import annotations

import pytest

from conv_finre_plus.common.pseudonyms import read_map_names

MAP = "data/questionnaires/pseudonym_map.json"


def real_name(user_id: str) -> str:
    """The name the trajectory file for `user_id` is stored under."""
    import json
    from pathlib import Path

    from multi_llm_finre.env import project_root

    path = Path(MAP)
    if not path.is_absolute():
        path = project_root() / path
    if not path.exists():
        pytest.skip(f"{MAP} is not on this machine")
    entry = json.loads(path.read_text(encoding="utf-8")).get(user_id)
    if not entry or not entry.get("real"):
        pytest.skip(f"{user_id} is not in {MAP}")
    return str(entry["real"])


def have_map() -> bool:
    return bool(read_map_names(MAP))
