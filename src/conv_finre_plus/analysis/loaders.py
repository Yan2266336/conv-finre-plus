"""Read lm-evaluation-harness sample files into a tidy frame.

Only `doc` and the model's raw response are consumed. Every metric is
recomputed downstream (spec §7), so the harness's own metric fields are
carried along for consistency checking and nothing else.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

_COLUMNS = [
    "model", "condition_name", "record_id", "user_id", "step",
    "final_rank", "json_valid", "perm_valid", "labels", "condition",
    "harness_metrics",
]

_HARNESS_METRIC_KEYS = (
    "uNDCG", "MRR", "HR@1", "HR@3", "tau_utility", "tau_momentum", "tau_safety",
)


@dataclass
class SampleRow:
    model: str
    condition_name: str
    record_id: str
    user_id: str
    step: int
    final_rank: Optional[List[str]]
    json_valid: bool
    perm_valid: bool
    labels: Dict[str, Any]
    condition: Dict[str, Any]
    harness_metrics: Dict[str, float]


# Reasoning models emit their working before the answer. Qwen3 wraps it in
# <think>...</think>, and leaving it in front of the JSON means the first
# brace found belongs to the reasoning rather than to the answer.
_THINK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK = re.compile(r"^.*?</(think|thinking|reasoning)>", re.DOTALL | re.IGNORECASE)


def _strip_reasoning(text: str) -> str:
    out = _THINK.sub("", text or "")
    # A block that opens and never closes ran out of budget: nothing after it
    # is an answer, but a stray opener before one should not hide it either.
    if "</think>" in out.lower() or "</thinking>" in out.lower():
        out = _OPEN_THINK.sub("", out)
    return out.strip()


def _strip_fences(text: str) -> str:
    out = _strip_reasoning(text)
    out = re.sub(r"^```(?:json)?\s*", "", out, flags=re.IGNORECASE)
    return re.sub(r"\s*```$", "", out).strip()


def parse_final_rank(text: str, candidates: Sequence[str]) -> Optional[List[str]]:
    """Extract a candidate permutation from a model response, or None."""
    body = _strip_fences(text)
    if not body:
        return None

    obj: Any = None
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", body, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                obj = None

    ranking: Optional[List[str]] = None
    if isinstance(obj, dict) and isinstance(obj.get("final_rank"), list):
        ranking = [str(t).strip().upper() for t in obj["final_rank"]]
    elif isinstance(obj, list):
        ranking = [str(t).strip().upper() for t in obj]

    if ranking is None:
        return None
    wanted = [c.upper() for c in candidates]
    if sorted(ranking) != sorted(wanted):
        return None
    return ranking


def load_samples(
    path: str | Path, model: str, condition_name: str = ""
) -> List[SampleRow]:
    rows: List[SampleRow] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            doc = raw.get("doc", {})
            meta = doc.get("meta", {})
            candidates = meta.get("candidate_tickers", [])
            responses = raw.get("filtered_resps") or [""]
            ranking = parse_final_rank(str(responses[0]), candidates)
            rows.append(
                SampleRow(
                    model=model,
                    condition_name=condition_name,
                    record_id=str(doc.get("id", "")),
                    user_id=str(doc.get("user_id", "")),
                    step=int(doc.get("step", 0)),
                    final_rank=ranking,
                    json_valid=bool(raw.get("json_valid", 0.0)),
                    perm_valid=ranking is not None,
                    labels=doc.get("labels", {}),
                    condition=meta.get("condition", {}),
                    harness_metrics={
                        k: float(raw[k]) for k in _HARNESS_METRIC_KEYS if k in raw
                    },
                )
            )
    return rows


def latest_sample_file(directory: str | Path) -> Path:
    files = sorted(Path(directory).glob("samples_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no samples_*.jsonl under {directory}")
    return files[-1]


def to_frame(rows: Sequence[SampleRow]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in _COLUMNS})
    return pd.DataFrame([asdict(r) for r in rows])[_COLUMNS]


def load_results_tree(
    root: str | Path,
    condition_name: str,
    models: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    root = Path(root)
    wanted = set(models) if models else None
    collected: List[SampleRow] = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        model = directory.name
        if wanted is not None and model not in wanted:
            continue
        try:
            path = latest_sample_file(directory)
        except FileNotFoundError:
            continue
        collected.extend(load_samples(path, model=model, condition_name=condition_name))
    return to_frame(collected)
