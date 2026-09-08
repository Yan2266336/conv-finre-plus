"""Ask a model for a ranking at every decision point, and record what it said.

The output is what `conv_finre_plus.analysis.loaders` already reads, so nothing
sits between a run and the analysis. Metrics are not computed here: only the
raw response is stored, and every score is derived from it downstream, so
redefining a metric never means running the models again.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from conv_finre_plus.analysis.loaders import parse_final_rank

from .backends.base import Backend, GenerationParams
from .describe import experiment_summary
from .dataset import (
    EvalRecord, answered_ids, as_sent, condition_name, read_condition,
)
from .plan import PromptGroup, group_by_prompts


@dataclass
class RunReport:
    model: str
    condition: str
    path: Path
    asked: int
    reused: int
    json_valid: int
    perm_valid: int
    seconds: float

    @property
    def total(self) -> int:
        return self.asked + self.reused


def _sample_line(record: EvalRecord, response: str) -> Dict[str, Any]:
    """One line in the format the analysis layer reads.

    `doc` is the dataset record verbatim so that the labels scored against are
    provably the ones the model was shown, rather than looked up again later
    from a file that may have been rebuilt in between.
    """
    ranking = parse_final_rank(response, record.candidates)
    return {
        "doc": {
            "id": record.record_id,
            "user_id": record.user_id,
            "step": record.step,
            "labels": record.labels,
            "meta": record.meta,
        },
        "filtered_resps": [response],
        "json_valid": float(_looks_like_json(response)),
        "perm_valid": float(ranking is not None),
    }


def _tally(path: Path, wanted: set) -> tuple:
    """(json_valid, perm_valid) already recorded, over `wanted` records only.

    The file may hold more than this run is about to report on -- an earlier
    `--limit 20` leaves twenty answers behind that a later `--limit 3` must not
    count, or the rate comes out above 100%.
    """
    json_ok = perm_ok = 0
    if not path.exists():
        return 0, 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            if str(row.get("doc", {}).get("id", "")) not in wanted:
                continue
            json_ok += int(row.get("json_valid", 0))
            perm_ok += int(row.get("perm_valid", 0))
    return json_ok, perm_ok


def _looks_like_json(text: str) -> bool:
    body = (text or "").strip()
    if body.startswith("```"):
        body = body.strip("`").removeprefix("json").strip()
    try:
        json.loads(body)
        return True
    except json.JSONDecodeError:
        return False



def _provenance(condition_path, records) -> Dict[str, Any]:
    """Where this condition came from, and what it holds.

    A sidecar written when a Hub config is downloaded says which repository and
    config; without one the data was read off disk. Either way the answer is in
    the result, because a path in a cache directory stops meaning anything as
    soon as the cache is cleared.
    """
    path = Path(condition_path)
    sidecar = path.with_name(f"{path.stem}.source.json")
    if sidecar.exists():
        source = json.loads(sidecar.read_text(encoding="utf-8"))
    else:
        source = {"kind": "local", "path": str(path)}
    meta = records[0].meta if records else {}
    source["tape_id"] = meta.get("tape_id", "")
    source["n_users"] = len({r.user_id for r in records})
    source["records"] = len(records)
    source["steps"] = sorted({r.step for r in records})[:1] + \
        sorted({r.step for r in records})[-1:]
    return source



def run_condition(
    backend: Backend,
    condition_path: str | Path,
    output_root: str | Path,
    *,
    params: Optional[GenerationParams] = None,
    batch_size: int = 32,
    limit: Optional[int] = None,
    model_name: Optional[str] = None,
    resume: bool = True,
    progress_every: int = 5,
    prompt_form: str = "prompt",
) -> RunReport:
    params = params or GenerationParams()
    records = read_condition(condition_path)
    if limit is not None:
        records = records[:limit]

    name = model_name or backend.model.replace("/", "__")
    cond = condition_name(condition_path)
    out_dir = Path(output_root) / cond / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "samples_cfp.jsonl"

    # Resuming is the normal case, not the exception: a run over a large model
    # outlives job time limits and API budgets alike.
    done = answered_ids(out_path) if resume else set()
    if not resume and out_path.exists():
        out_path.unlink()
    todo = [r for r in records if r.record_id not in done]
    # `reused` is how many of *these* records were already answered, not how
    # many answers the file happens to contain.

    started = time.time()
    # Counting only what this invocation answered describes the invocation, not
    # the file. A condition finished by an earlier run then reports zero of
    # zero valid, which reads as a model that failed on everything.
    wanted = {r.record_id for r in records}
    json_ok, perm_ok = _tally(out_path, wanted) if done else (0, 0)
    with out_path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), batch_size):
            chunk = todo[start:start + batch_size]
            answers = backend.generate(
                [as_sent(r, prompt_form) for r in chunk], params)
            if len(answers) != len(chunk):
                raise RuntimeError(
                    f"{backend.name} returned {len(answers)} answers for "
                    f"{len(chunk)} prompts; the two must line up by position"
                )
            for record, answer in zip(chunk, answers):
                line = _sample_line(record, answer)
                json_ok += int(line["json_valid"])
                perm_ok += int(line["perm_valid"])
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")
            handle.flush()
            batch_no = start // batch_size + 1
            if progress_every and batch_no % progress_every == 0:
                seen = min(start + batch_size, len(todo))
                print(f"  {name} / {cond}: {seen}/{len(todo)}  "
                      f"perm_valid {perm_ok}/{seen}", flush=True)

    report = RunReport(
        model=name, condition=cond, path=out_path, asked=len(todo),
        reused=len(records) - len(todo), json_valid=json_ok,
        perm_valid=perm_ok, seconds=time.time() - started,
    )
    _write_manifest(out_dir, backend, params, report, condition_path,
                    records, prompt_form)
    return report


def _write_manifest(
    out_dir: Path, backend: Backend, params: GenerationParams,
    report: RunReport, condition_path: str | Path,
    records: Sequence[EvalRecord], prompt_form: str = "prompt",
) -> None:
    condition_axes = records[0].meta.get("condition", {}) if records else {}
    (out_dir / "run_meta.json").write_text(json.dumps({
        "model": report.model,
        "backend": backend.name,
        "model_id": backend.model,
        "condition": report.condition,
        "condition_path": str(condition_path),
        # What this run measured, in English and in its axes, so the result
        # explains itself without the condition matrix to hand.
        "experiment": experiment_summary(condition_axes),
        "condition_axes": condition_axes,
        "dataset": _provenance(condition_path, records),
        "prompt_form": prompt_form,
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "records": report.total,
        "asked_this_run": report.asked,
        "reused_from_earlier_run": report.reused,
        "json_valid": report.json_valid,
        "perm_valid": report.perm_valid,
        "params": {
            "temperature": params.temperature, "top_p": params.top_p,
            "max_tokens": params.max_tokens, "seed": params.seed,
            "extra": params.extra,
        },
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def run_conditions(
    backend: Backend,
    condition_paths: Sequence[str | Path],
    output_root: str | Path,
    **kwargs: Any,
) -> List[RunReport]:
    reports = []
    for path in condition_paths:
        report = run_condition(backend, path, output_root, **kwargs)
        _report_line(report.model, report)
        reports.append(report)
    return reports


def replay_group(
    group: PromptGroup, output_root: str | Path, model_name: str,
    limit: Optional[int] = None,
) -> List[RunReport]:
    """Write the leader's answers out for every condition that shares its prompts.

    The response to a prompt does not depend on which labels it will be scored
    against, so a condition that differs only in the label computation gets the
    answers already paid for rather than a second call.
    """
    root = Path(output_root)
    leader_path = root / condition_name(group.leader) / model_name / "samples_cfp.jsonl"
    answers = {}
    with leader_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            answers[row["doc"]["id"]] = row["filtered_resps"][0]

    reports = []
    for follower in group.followers:
        records = read_condition(follower)
        # A partial run answers only the records it asked for, so the fan-out
        # covers the same prefix. Without this a `--limit 3` trial demanded
        # answers for all 966 and failed as though the grouping were wrong.
        if limit is not None:
            records = records[:limit]
        missing = [r.record_id for r in records if r.record_id not in answers]
        if missing:
            raise RuntimeError(
                f"{condition_name(follower)} shares prompts with "
                f"{condition_name(group.leader)} but {len(missing)} of its "
                "records have no answer there; the grouping is wrong"
            )
        out_dir = root / condition_name(follower) / model_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "samples_cfp.jsonl"
        json_ok = perm_ok = 0
        with out_path.open("w", encoding="utf-8") as handle:
            for record in records:
                line = _sample_line(record, answers[record.record_id])
                json_ok += int(line["json_valid"])
                perm_ok += int(line["perm_valid"])
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        follower_axes = records[0].meta.get("condition", {}) if records else {}
        (out_dir / "run_meta.json").write_text(json.dumps({
            "model": model_name,
            "condition": condition_name(follower),
            "answers_reused_from": condition_name(group.leader),
            "reason": "identical prompts; the conditions differ only in labels",
            # The answers came from elsewhere; what this condition measures is
            # its own, and that is the part someone reading the results needs.
            "experiment": experiment_summary(follower_axes),
            "condition_axes": follower_axes,
            "dataset": _provenance(follower, records),
            "records": len(records),
            "json_valid": json_ok, "perm_valid": perm_ok,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        reports.append(RunReport(
            model=model_name, condition=condition_name(follower), path=out_path,
            asked=0, reused=len(records), json_valid=json_ok,
            perm_valid=perm_ok, seconds=0.0))
    return reports


def _report_line(
    model: str, report: RunReport, reused_prompts: bool = False
) -> None:
    """One line per condition.

    The share is over the records that were answered, not over the ones this
    invocation asked for: a condition served entirely from an earlier run asked
    for nothing, and dividing by that printed 0.0% for work that had in fact
    succeeded.
    """
    answered = report.asked + report.reused
    share = report.perm_valid / answered if answered else 0.0
    how = (f"复用同提示的回答 {report.reused} 条" if reused_prompts
           else f"本次 {report.asked}, 缓存 {report.reused}")
    when = "" if reused_prompts else f"  用时 {report.seconds / 60:.1f} 分"
    print(f"[{model}] {report.condition}: {answered} 条 ({how}) "
          f"可解析排名 {share:.1%}{when}", flush=True)


def run_grouped(
    backend: Backend,
    condition_paths: Sequence[str | Path],
    output_root: str | Path,
    *,
    model_name: Optional[str] = None,
    **kwargs: Any,
) -> List[RunReport]:
    """Run each distinct set of prompts once, then fan the answers out."""
    name = model_name or backend.model.replace("/", "__")
    reports: List[RunReport] = []
    # Grouped by what would be sent, so the grouping cannot claim two
    # conditions share answers under a form that was not the one used.
    for group in group_by_prompts(condition_paths, kwargs.get("prompt_form", "prompt")):
        report = run_condition(
            backend, group.leader, output_root, model_name=name, **kwargs)
        _report_line(name, report)
        reports.append(report)
        for echoed in replay_group(
            group, output_root, name, limit=kwargs.get("limit")
        ):
            _report_line(name, echoed, reused_prompts=True)
            reports.append(echoed)
    return reports
