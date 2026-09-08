"""Reading a condition's records, and knowing which are already answered."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence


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


def _plain(value: Any) -> Any:
    """Arrow gives lists back as arrays and structs as mappings.

    A record read from the Hub has to equal the same record read from a file,
    or a score depends on where the data was fetched from.
    """
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return _plain(value.tolist())
    return value


def records_from_rows(rows: Iterable[Dict[str, Any]]) -> List[EvalRecord]:
    """Records from rows, whatever produced them -- a file or the Hub."""
    records: List[EvalRecord] = []
    for raw in rows:
        records.append(
            EvalRecord(
                record_id=str(raw["id"]),
                user_id=str(raw.get("user_id", "")),
                step=int(raw.get("step", 0)),
                messages=[dict(_plain(m)) for m in raw["messages"]],
                labels=_plain(dict(raw.get("labels") or {})),
                meta=_plain(dict(raw.get("meta") or {})),
                prompt=str(raw.get("prompt") or ""),
            )
        )
    return records


def read_condition(path: str | Path) -> List[EvalRecord]:
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    records = records_from_rows(rows)
    if not records:
        raise ValueError(f"{path} holds no records")
    return records


def condition_source_name(repo_id: str, config: str) -> str:
    """What a Hub condition's results directory is called.

    Repository as well as config: `conv-finre-plus` and
    `conv-finre-plus-single-agent` both have a `hist-full`, and one directory
    for the two would silently merge the arms the comparison is between.
    """
    return f"{repo_id.split('/')[-1]}__{config}"


def _hub_config_names(repo_id: str) -> List[str]:
    from datasets import get_dataset_config_names

    return sorted(get_dataset_config_names(repo_id))


def hub_configs(repo_id: str, patterns: Optional[Sequence[str]] = None) -> List[str]:
    """The configs a Hub dataset offers, narrowed by substring.

    Matched against the condition's full name -- `<repo>__<config>` -- because
    that is what a run reports and what its output directory is called, so
    `--condition` takes the string the user has in front of them. A bare config
    name is a substring of it and still matches.
    """
    names = _hub_config_names(repo_id)
    if patterns:
        names = [n for n in names
                 if any(p in condition_source_name(repo_id, n) for p in patterns)]
    return names


def read_hub_condition(repo_id: str, config: str) -> List[EvalRecord]:
    """One config of a Hub dataset, as the same records a file would give."""
    from datasets import load_dataset

    data = load_dataset(repo_id, config, split="test")
    records = records_from_rows(data)
    if not records:
        raise ValueError(f"{repo_id}:{config} holds no records")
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


def materialize_hub_dataset(
    repo_id: str,
    patterns: Optional[Sequence[str]] = None,
    cache_dir: str | Path = ".cache/cfp_datasets",
) -> List[Path]:
    """Download a Hub dataset's configs and write them as condition files.

    Downloading into the same jsonl a local build produces means there is one
    code path below this line: grouping, resume, output directories and the
    analysis stage cannot tell, and do not have to, whether the data came from
    the Hub or from disk. The file is kept, so a rerun costs nothing.

    Named by repository and config together, because two arms both have a
    `hist-full` and one file for the two would merge the comparison.
    """
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for config in hub_configs(repo_id, patterns):
        path = root / f"{condition_source_name(repo_id, config)}.jsonl"
        if not path.exists():
            records = read_hub_condition(repo_id, config)
            partial = path.with_suffix(".jsonl.partial")
            with partial.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps({
                        "id": record.record_id, "user_id": record.user_id,
                        "step": record.step, "messages": record.messages,
                        "prompt": record.prompt, "labels": record.labels,
                        "meta": record.meta,
                    }, ensure_ascii=False) + "\n")
            # Renamed only once it is whole: an interrupted download that left
            # a short file behind would be read as a complete condition.
            partial.replace(path)
        path.with_name(f"{path.stem}.source.json").write_text(json.dumps({
            "kind": "hub", "repo_id": repo_id, "config": config,
        }, indent=2), encoding="utf-8")
        written.append(path)
    return written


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
