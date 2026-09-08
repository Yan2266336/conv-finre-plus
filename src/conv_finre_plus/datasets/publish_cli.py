"""Push the built evaluation sets to the Hub, one repository per arm."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import yaml

from ..common.config import load_dataset_config
from .conditions import primary_condition
from .publish import plan_publication, publish


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/datasets/publish.yaml")
    ap.add_argument("--datasets-root", default="outputs/cfp_datasets")
    ap.add_argument("--only", action="append",
                    help="publish only these runs (repeatable)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check and stage, upload nothing")
    ap.add_argument("--public", action="store_true",
                    help="override the config and publish publicly")
    ap.add_argument("--workdir", default=None,
                    help="where the parquet is staged (default: a temp dir)")
    args = ap.parse_args(argv)

    from multi_llm_finre.env import load_dotenv_file
    import os

    load_dotenv_file()
    spec = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    owner = spec["owner"]
    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="cfp-publish-"))

    token = None
    if not args.dry_run:
        for var in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            if os.environ.get(var):
                token = os.environ[var]
                break
        if token is None:
            print("no Hugging Face token: add HF_TOKEN=hf_... to .env "
                  "(a token with write access)", file=sys.stderr)
            return 2

    failures = 0
    for entry in spec["datasets"]:
        run = entry["run"]
        if args.only and run not in args.only:
            continue
        directory = Path(args.datasets_root) / run
        if not directory.is_dir():
            print(f"{run}: not built under {args.datasets_root}, skipped")
            continue
        base = primary_condition(
            load_dataset_config(entry["baseline_from"]).conditions)
        plan = plan_publication(
            directory,
            repo_id=f"{owner}/{entry['repo']}",
            baseline=base.as_dict() if base is not None else None,
            private=not args.public and spec.get("private", True),
            description=(entry.get("description") or "").strip(),
        )
        visibility = "private" if plan.private else "PUBLIC"
        print(f"\n=== {plan.repo_id} ({visibility}), "
              f"{len(plan.configs)} config(s), default {plan.default_config}")
        try:
            report = publish(plan, workdir, token=token, dry_run=args.dry_run,
                             pseudonym_map=spec.get(
                                 "pseudonym_map",
                                 "data/questionnaires/pseudonym_map.json"))
        except RuntimeError as error:
            failures += 1
            print(error, file=sys.stderr)
            continue
        for name, rows in sorted(report["configs"].items()):
            print(f"    {name:34s} {rows:5d} records")
        print(f"    checked against {report['checked_against']} real names")
        print(f"    {report['url']}")

    print(f"\nstaged under {workdir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
