"""Publish simulated episodes to the Hub, after the real-name check (spec §4)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

from cfp_eval.hub import HubTarget, UploadReport, check_before_publish, real_names, resolve_token

from .harness import SECRET_VARS

_FILES = ("trajectory.json", "episode_meta.json", "env_log.jsonl")


def sim_files_to_publish(root: str | Path) -> List[Path]:
    base = Path(root)
    return sorted(p for p in base.rglob("*") if p.is_file() and (
        p.name in _FILES or p.parent.name == "transcript"
        or (p.name == "TASK.md" and p.parent.name == "workspace")))


def secret_problems(files: List[Path]) -> List[str]:
    """Files that contain the value of a provider key set in this environment.
    Only the variable's name is reported, never its value."""
    secrets = {name: os.environ[name] for name in SECRET_VARS
               if len(os.environ.get(name, "")) >= 8}
    problems: List[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, value in secrets.items():
            if value in text:
                problems.append(f"{path} contains the value of {name}")
    return problems


def publish_simulations(root: str | Path, target: HubTarget, dry_run: bool = False) -> UploadReport:
    files = sim_files_to_publish(root)
    problems = (check_before_publish(files, real_names(target.pseudonym_map))
                + secret_problems(files))
    if problems:
        raise RuntimeError("refusing to publish:\n  " + "\n  ".join(problems))
    report = UploadReport(repo_id=target.repo_id, private=target.private, files=list(files),
                          bytes_sent=sum(f.stat().st_size for f in files))
    if dry_run:
        report.url = f"(dry run) https://huggingface.co/datasets/{target.repo_id}"
        return report
    from huggingface_hub import HfApi

    api = HfApi(token=resolve_token(target))
    api.create_repo(repo_id=target.repo_id, repo_type="dataset", private=target.private,
                    exist_ok=True)
    base = Path(root)
    api.upload_folder(folder_path=str(base), repo_id=target.repo_id, repo_type="dataset",
                      allow_patterns=[str(p.relative_to(base)) for p in files],
                      commit_message=target.commit_message or "Add agentic-user episodes")
    report.url = f"https://huggingface.co/datasets/{target.repo_id}"
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Publish agentic-user episodes.")
    parser.add_argument("--root", default="outputs/cfp_sim")
    parser.add_argument("--repo", default="YanAdjeNole/conv-finre-plus-simulations")
    parser.add_argument("--dry-run", action="store_true")
    ns = parser.parse_args(argv)
    report = publish_simulations(ns.root, HubTarget(repo_id=ns.repo, private=True),
                                 dry_run=ns.dry_run)
    print(f"{len(report.files)} files, {report.bytes_sent} bytes -> {report.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
