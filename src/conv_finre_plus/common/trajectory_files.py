"""Parsing participant names out of trajectory filenames.

The convention is ``run_summary_<date>_<uuid> - <Name>.json``, but the
separator is hand-typed and does drift (one file in the 42-participant set
reads ``<uuid>-User_10``). Splitting on " - " drops those participants
silently, so parsing anchors on the UUID instead, which has a fixed shape.
"""
from __future__ import annotations

import glob
import os
import re
from typing import Dict, Optional

_FILENAME = re.compile(
    r"^run_summary_\d{4}-\d{2}-\d{2}_"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"\s*-\s*(?P<name>.+)\.json$"
)


def participant_name(filename: str) -> Optional[str]:
    """Extract the participant name, or None if the filename does not match."""
    match = _FILENAME.match(os.path.basename(filename))
    return match.group("name").strip() if match else None


def discover_trajectories(directory: str) -> Dict[str, str]:
    """Map normalised participant name -> trajectory path."""
    from .questionnaire import normalize_name

    mapping: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(directory, "run_summary_*.json"))):
        name = participant_name(path)
        if name:
            mapping[normalize_name(name)] = path
    return mapping
