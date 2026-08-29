"""Does a directory of conversations come from one run?

A generation run overwrites the previous one file by file, so a run that stops
part-way leaves its own output mixed with what was there before. Nothing in the
data says so: the conversations parse, the metrics pass, and RUN_CONFIG.txt --
written only on a clean finish -- describes whichever run last completed. Seven
participants once sat in a directory under a different version of the guards
from the other thirty-five, and every quality check passed on the mixture.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List


def run_ids(directory: str) -> Counter:
    """How many conversations carry each run id."""
    counts: Counter = Counter()
    for path in sorted(Path(directory).glob("User_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        counts[record.get("generation", {}).get("run_id", "")] += 1
    return counts


def conversations_share_one_run(directory: str) -> List[str]:
    """Complaints about a directory whose contents do not agree.

    Empty means every conversation names the same run, and that run is the one
    the manifest describes.
    """
    counts = run_ids(directory)
    if not counts:
        return [f"{directory} holds no conversations"]

    problems = []
    # An unstamped conversation predates the stamping, so it cannot be told
    # apart from any other unstamped one. Treating the empty id as a shared id
    # passes a directory whose provenance is exactly what cannot be checked.
    if "" in counts:
        problems.append(
            f"{directory} has {counts['']} conversations with no run id, so "
            "which run produced them cannot be established from the data"
        )
    if len(counts) > 1:
        listed = ", ".join(f"{rid or '(unstamped)'}: {n}" for rid, n in counts.most_common())
        problems.append(
            f"{directory} mixes {len(counts)} runs -- {listed}. Re-run it so "
            "every participant comes from one version of the code."
        )
    manifest = Path(directory) / "run_manifest.json"
    if manifest.exists():
        expected = json.loads(manifest.read_text(encoding="utf-8")).get("run_id", "")
        seen = set(counts)
        if expected and seen != {expected}:
            problems.append(
                f"{directory} carries run ids {sorted(seen)} but its manifest "
                f"describes {expected!r}"
            )
    return problems
