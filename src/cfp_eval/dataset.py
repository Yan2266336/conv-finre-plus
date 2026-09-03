"""Reading a condition's records, and knowing which are already answered."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence


@dataclass(frozen=True)
class EvalRecord:
    """One decision point: the conversation so far, and what it is scored on."""

    record_id: str
    user_id: str
    step: int
    messages: List[Dict[str, str]]
    labels: Dict[str, Any]
    meta: Dict[str, Any]
    # The same conversation flattened into one string, with each turn headed by
    # who spoke. The datasets carry both; which one is sent is `prompt_form`.
    prompt: str = ""

    @property
    def candidates(self) -> List[str]:
        return list(self.meta.get("candidate_tickers", []))


def read_condition(path: str | Path) -> List[EvalRecord]:
    records: List[EvalRecord] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            records.append(
                EvalRecord(
                    record_id=str(raw["id"]),
                    user_id=str(raw.get("user_id", "")),
                    step=int(raw.get("step", 0)),
                    messages=list(raw["messages"]),
                    labels=dict(raw.get("labels", {})),
                    meta=dict(raw.get("meta", {})),
                    prompt=str(raw.get("prompt", "")),
                )
            )
    if not records:
        raise ValueError(f"{path} holds no records")
    return records


PROMPT_FORMS = ("prompt", "messages")


def as_sent(record: "EvalRecord", form: str = "prompt") -> List[Dict[str, str]]:
    """The turns a provider is actually given for this record.

    `prompt` is the default because it is byte-identical whatever the vendor:
    the conversation flattened into one user turn, with each speaker named in
    the text. Scores from different providers are only comparable if they were
    asked the same thing, and the chat form is not the same thing twice -- the
    transcript's roles are `advisor` and `user`, and every provider has its own
    opinion about what may be sent and in what order.
    """
    from .backends.base import as_chat_turns

    if form == "messages":
        return as_chat_turns(record.messages)
    if form != "prompt":
        raise ValueError(f"unknown prompt_form {form!r}; expected one of {PROMPT_FORMS}")
    text = record.prompt
    if not text:
        raise ValueError(
            f"{record.record_id} has no flattened prompt; rebuild the dataset "
            "or run with prompt_form: messages"
        )
    return [{"role": "user", "content": text}]


def condition_name(path: str | Path) -> str:
    """The condition a file describes, taken from its name."""
    return Path(path).stem


def find_conditions(
    root: str | Path, patterns: Optional[Sequence[str]] = None
) -> List[Path]:
    """Condition files under `root`, optionally narrowed by substring.

    A run over every condition is 14,490 records per model, so the usual case
    is a few named conditions rather than all of them.
    """
    files = sorted(Path(root).rglob("*.jsonl"))
    if patterns:
        files = [f for f in files if any(p in f.name for p in patterns)]
    # `main.jsonl` is a short name for the baseline condition, so a directory
    # holds two names for one file. Keeping both would run those prompts twice
    # and file the answers under two conditions; the link resolves to the
    # condition's own name, which is what the output directory should be called.
    chosen: Dict[Path, Path] = {}
    for path in files:
        target = path.resolve()
        if path.is_symlink():
            chosen.setdefault(target, target)
        else:
            chosen[target] = path
    return sorted(chosen.values())


def answered_ids(path: str | Path) -> set:
    """Record ids already present in a partially written output file.

    A run over a large model is long enough that losing it to a preempted job
    or an exhausted key is the normal case, not the exception.
    """
    done = set()
    file = Path(path)
    if not file.exists():
        return done
    with file.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(str(json.loads(line)["doc"]["id"]))
            except (json.JSONDecodeError, KeyError):
                # A line truncated by a killed process: everything after it is
                # unusable too, so stop and let those records be redone.
                break
    return done
