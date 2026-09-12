"""python -m cfp_eval.cli --config configs/eval/<name>.yaml [--model NAME]"""
from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from .backends.factory import build_backend
from .config import load_eval_config
from .dataset import find_conditions, materialize_hub_dataset
from .plan import describe, group_by_prompts
from .runner import run_grouped


def main() -> None:
    ap = argparse.ArgumentParser(description="Score models on Conv-FinRe+")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", action="append", default=None,
                    help="run only these models from the config (repeatable)")
    ap.add_argument("--condition", action="append", default=None,
                    help="override the config's condition patterns")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N records per condition, for a smoke run")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--list", action="store_true",
                    help="show what would run, without calling any model")
    ap.add_argument("--upload", action="store_true",
                    help="publish the results to the Hugging Face Hub when the "
                         "run finishes; local files are kept either way")
    ap.add_argument("--hub-repo", metavar="OWNER/NAME",
                    help="the repository to publish to (overrides the config)")
    ap.add_argument("--public", dest="private", action="store_false",
                    default=None,
                    help="make the repository public (private by default)")
    ap.add_argument("--private", dest="private", action="store_true",
                    default=None, help="make the repository private (default)")
    ap.add_argument("--upload-only", action="store_true",
                    help="publish the results already under output_root and "
                         "evaluate nothing; for a run that finished but whose "
                         "upload did not")
    ap.add_argument("--dry-run-upload", action="store_true",
                    help="run the pre-publication checks and report what would "
                         "be sent, without sending it")
    ap.add_argument("--hub-dataset", action="append", metavar="OWNER/NAME",
                    help="read conditions from this Hub dataset instead of "
                         "the local build (repeatable)")
    ap.add_argument("--local", action="store_true",
                    help="ignore the config's hub_datasets and read the local "
                         "build under dataset_root")
    ap.add_argument("--describe", metavar="MODEL",
                    help="print one model's serving needs as shell variables, "
                         "for a launcher to read")
    args = ap.parse_args()

    cfg = load_eval_config(args.config)

    if args.describe:
        from .backends.factory import needs_server, serving_spec

        spec = cfg.models.get(args.describe)
        if spec is None:
            raise SystemExit(
                f"{args.describe!r} is not in {args.config}. Known models: "
                + ", ".join(sorted(cfg.models)))
        serve = serving_spec(spec)
        print(f"CFP_NEEDS_SERVER={int(needs_server(spec))}")
        print(f"CFP_KIND={spec.get('kind','')}")
        print(f"CFP_MODEL_PATH={serve.get('model_path', spec.get('model',''))}")
        print(f"CFP_TP={serve.get('tp', 1)}")
        print(f"CFP_CONTEXT_LENGTH={serve.get('context_length', 32768)}")
        print(f"CFP_MEM_FRACTION={serve.get('mem_fraction', 0.85)}")
        # Quoted: a shell eval's this, and flags with spaces must arrive as one
        # variable rather than as several.
        print("CFP_EXTRA_ARGS=" + shlex.quote(str(serve.get("extra_args", ""))))
        return
    # Nothing to evaluate, so nothing to read: no datasets, no models, no GPU.
    # The point is a second chance at the publication, not a second run.
    if args.upload_only:
        _publish(cfg, args)
        return

    patterns = args.condition or cfg.conditions
    repos = [] if args.local else (args.hub_dataset or cfg.hub_datasets)
    if repos:
        paths = []
        for repo in repos:
            got = materialize_hub_dataset(repo, patterns, cfg.hub_cache)
            print(f"{repo}: {len(got)} condition(s) from the Hub", flush=True)
            paths.extend(got)
    else:
        paths = find_conditions(cfg.dataset_root, patterns)
    if not paths:
        raise SystemExit(
            f"no conditions matching {patterns} in "
            + (", ".join(repos) if repos else cfg.dataset_root))

    wanted = args.model or list(cfg.models)
    missing = [m for m in wanted if m not in cfg.models]
    if missing:
        raise SystemExit(f"not in the config: {missing}")

    groups = group_by_prompts(paths)
    if args.list:
        print(f"{len(wanted)} 个模型:")
        for m in wanted:
            print(f"  {m}: {cfg.models[m].get('kind')} {cfg.models[m].get('model')}")
        print(describe(groups))
        return
    print(describe(groups), flush=True)

    for name in wanted:
        backend = build_backend(cfg.models[name])
        run_grouped(
            backend, paths, cfg.output_root, params=cfg.params_for(name),
            batch_size=cfg.batch_size,
            limit=args.limit if args.limit is not None else cfg.limit,
            model_name=name, resume=not args.no_resume,
            prompt_form=cfg.prompt_form,
        )
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    if args.upload or args.dry_run_upload:
        _publish(cfg, args)


def _publish(cfg, args) -> None:
    from . import hub as hub_module
    from .hub import describe as describe_upload
    from .hub import target_from_config

    target = target_from_config(
        cfg.hub,
        {"repo_id": args.hub_repo, "private": args.private},
    )
    if target is None:
        raise SystemExit(
            "publishing needs a repository: set hub.repo_id in the config "
            "or pass --hub-repo OWNER/NAME")
    # Looked up on the module rather than imported by name, so a test can stand
    # in for it without the import having already bound the real one.
    report = hub_module.upload_results(
        cfg.output_root, target, dry_run=args.dry_run_upload)
    print(describe_upload(report, dry_run=args.dry_run_upload))


if __name__ == "__main__":
    main()
