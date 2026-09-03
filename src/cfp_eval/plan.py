"""Which conditions actually need the model run, and which can reuse an answer.

Several conditions differ only in how the labels are computed -- the sign of
the fitted risk aversion, the utility functional form, whether the preference
was estimated causally or with hindsight. The prompts are byte-identical, so a
model's answer to one is its answer to all of them: of the 27 condition files
built so far, only 18 carry a distinct set of prompts, and one group of 8 would
otherwise be paid for eight times over.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from .dataset import as_sent, condition_name, read_condition


def prompt_fingerprint(path: str | Path, form: str = "prompt") -> str:
    """A hash of what would actually be sent for a condition, in order.

    Of what is sent, not of what the file holds: two conditions can carry the
    same chat turns and different flattened prompts, and answers may only be
    shared between conditions that would have been asked the same thing.
    """
    digest = hashlib.sha256()
    for record in read_condition(path):
        digest.update(record.record_id.encode("utf-8"))
        digest.update(
            json.dumps(as_sent(record, form), sort_keys=True, ensure_ascii=False)
            .encode("utf-8")
        )
    return digest.hexdigest()[:16]


@dataclass
class PromptGroup:
    """Conditions sharing one set of prompts. The first is the one run."""

    fingerprint: str
    paths: List[Path]

    @property
    def leader(self) -> Path:
        return self.paths[0]

    @property
    def followers(self) -> List[Path]:
        return self.paths[1:]


def group_by_prompts(
    paths: Sequence[str | Path], form: str = "prompt"
) -> List[PromptGroup]:
    groups: Dict[str, List[Path]] = {}
    for path in paths:
        groups.setdefault(prompt_fingerprint(path, form), []).append(Path(path))
    # Sorted names inside a group so which condition leads does not depend on
    # the order the files happened to be listed in.
    return [PromptGroup(f, sorted(p, key=lambda x: x.name))
            for f, p in sorted(groups.items())]


def describe(groups: Sequence[PromptGroup]) -> str:
    lines = []
    total = sum(len(g.paths) for g in groups)
    saved = total - len(groups)
    lines.append(f"{total} 个条件 -> {len(groups)} 组提示"
                 + (f"，省下 {saved} 次重复推理" if saved else ""))
    for group in groups:
        lines.append(f"  {condition_name(group.leader)}")
        for follower in group.followers:
            lines.append(f"    = {condition_name(follower)}  (复用)")
    return "\n".join(lines)
