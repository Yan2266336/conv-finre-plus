"""Publishing a run's results to the Hugging Face Hub.

Local files are always written first and are never removed: the upload is a
copy, so a failed or refused publish costs nothing.

Publishing cannot be taken back -- a repository can be deleted, but not
un-downloaded -- so the contents are checked before they leave the machine
rather than after. The check looks for the participants' real names, which live
in the pseudonym map beside the questionnaire and must never appear in anything
published.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_TOKEN_VARS = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN")


@dataclass
class HubTarget:
    """Where a run's results should be published, and how."""

    repo_id: str
    private: bool = True
    repo_type: str = "dataset"
    path_in_repo: str = ""
    token_env: Optional[str] = None
    commit_message: str = ""
    # Where the real names live. Nothing carrying one may be published.
    pseudonym_map: str = "data/questionnaires/pseudonym_map.json"


@dataclass
class UploadReport:
    repo_id: str
    private: bool
    files: List[Path] = field(default_factory=list)
    url: str = ""
    bytes_sent: int = 0


def resolve_token(target: HubTarget) -> str:
    """The token for this upload, which has to be written down in .env.

    The file is read here rather than left to the caller, so the token is found
    the same way whether the run came from a shell in the project root, from a
    subdirectory, or from a batch scheduler. A token cached by
    `huggingface-cli login` is deliberately not accepted: a scheduled job does
    not run as the person who logged in, and an upload that works interactively
    and fails overnight is worse than one that never worked.
    """
    from multi_llm_finre.env import find_dotenv, load_dotenv_file, project_root

    load_dotenv_file()
    names = (target.token_env,) if target.token_env else _TOKEN_VARS
    for name in names:
        if name and os.environ.get(name):
            return os.environ[name]
    wanted = next(n for n in names if n)
    where = find_dotenv() or (project_root() / ".env")
    raise ValueError(
        f"no Hugging Face token. Add a line to {where}\n"
        f"    {wanted}=hf_xxxxxxxxxxxxxxxx\n"
        "using a token with write access (huggingface.co/settings/tokens). "
        "The file is gitignored."
    )


def real_names(path: str | Path) -> List[str]:
    """The names the pseudonyms stand for, if the map is on this machine.

    A relative path is read from the project root, not the working directory: a
    check that quietly finds no map is a check that passes everything.
    """
    from multi_llm_finre.env import project_root

    file = Path(path)
    if not file.is_absolute():
        file = project_root() / file
    if not file.exists():
        return []
    mapping = json.loads(file.read_text(encoding="utf-8"))
    return [v.get("real", "") for v in mapping.values() if isinstance(v, dict)]


def files_to_publish(root: str | Path) -> List[Path]:
    """The result files under `root`, in a stable order."""
    base = Path(root)
    wanted = ("samples_cfp.jsonl", "run_meta.json")
    return sorted(p for p in base.rglob("*") if p.is_file() and p.name in wanted)


def check_before_publish(
    files: Sequence[Path], names: Sequence[str]
) -> List[str]:
    """Reasons not to publish these files. Empty means they are safe to send."""
    from conv_finre_plus.common.pseudonyms import contains_any_name

    problems: List[str] = []
    if not files:
        problems.append("there is nothing to publish under the results root")
    if not names:
        problems.append(
            "the pseudonym map was not found, so the results cannot be checked "
            "for real names; publishing unchecked is not allowed"
        )
        return problems
    for path in files:
        found = contains_any_name(path.read_text(encoding="utf-8"), names)
        if found is not None:
            problems.append(f"{path} names a real participant ({found!r})")
    return problems


def upload_results(
    root: str | Path,
    target: HubTarget,
    *,
    dry_run: bool = False,
) -> UploadReport:
    """Copy a run's results to the Hub, after checking they may leave."""
    files = files_to_publish(root)
    problems = check_before_publish(files, real_names(target.pseudonym_map))
    if problems:
        raise RuntimeError(
            "refusing to publish:\n  " + "\n  ".join(problems))

    base = Path(root)
    report = UploadReport(
        repo_id=target.repo_id, private=target.private, files=list(files),
        bytes_sent=sum(f.stat().st_size for f in files),
    )
    if dry_run:
        report.url = f"(dry run) https://huggingface.co/datasets/{target.repo_id}"
        return report

    from huggingface_hub import HfApi

    token = resolve_token(target)
    api = HfApi(token=token)
    api.create_repo(
        repo_id=target.repo_id, repo_type=target.repo_type,
        private=target.private, exist_ok=True,
    )
    message = target.commit_message or (
        "Conv-FinRe+ evaluation results, "
        f"{datetime.now().astimezone():%Y-%m-%d %H:%M}"
    )
    api.upload_folder(
        folder_path=str(base),
        repo_id=target.repo_id,
        repo_type=target.repo_type,
        path_in_repo=target.path_in_repo or "",
        allow_patterns=["**/samples_cfp.jsonl", "**/run_meta.json"],
        commit_message=message,
    )
    kind = "datasets/" if target.repo_type == "dataset" else ""
    report.url = f"https://huggingface.co/{kind}{target.repo_id}"
    return report


def describe(report: UploadReport, dry_run: bool = False) -> str:
    visibility = "private" if report.private else "PUBLIC"
    verb = "would upload" if dry_run else "uploaded"
    mb = report.bytes_sent / 1e6
    return (f"{verb} {len(report.files)} file(s), {mb:.1f} MB -> "
            f"{report.repo_id} ({visibility})\n  {report.url}")


def target_from_config(
    cfg: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None
) -> Optional[HubTarget]:
    """Build a target from a config's `hub:` block, or None if not configured."""
    block = dict(cfg or {})
    block.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if not block.get("repo_id"):
        return None
    return HubTarget(
        repo_id=str(block["repo_id"]),
        # Private unless the config says otherwise: the safe default for
        # anything derived from people's data is not to publish it widely.
        private=bool(block.get("private", True)),
        repo_type=str(block.get("repo_type", "dataset")),
        path_in_repo=str(block.get("path_in_repo", "")),
        token_env=block.get("token_env"),
        commit_message=str(block.get("commit_message", "")),
        pseudonym_map=str(block.get(
            "pseudonym_map", "data/questionnaires/pseudonym_map.json")),
    )
