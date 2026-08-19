from __future__ import annotations

import argparse

from ..common.config import load_generation_config
from .preflight import preflight
from .runner import GenerationRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Conv-FinRe+ canonical conversations."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=None,
                        help="Generate only the first N participants.")
    parser.add_argument("--user-name", default=None)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run the data checks and print what would be generated, "
             "without making a single API call.")
    parser.add_argument(
        "--skip-preflight", action="store_true",
        help="Generate even if the data checks fail. Only for a run you have "
             "already inspected -- unmatched participants are dropped silently.")
    args = parser.parse_args()

    cfg = load_generation_config(args.config)

    report = preflight(cfg)
    print(report.render())
    print()

    if not report.ok and not args.skip_preflight:
        raise SystemExit(
            "preflight failed; fix the data or pass --skip-preflight to proceed "
            "anyway (the listed participants will be dropped)")

    if args.dry_run:
        planned = report.n_matched if args.limit is None else min(
            args.limit, report.n_matched)
        print(f"dry run: would generate {planned} participant(s) x "
              f"{cfg.max_steps} steps using arch={cfg.arch}, mode={cfg.mode}")
        for role, spec in sorted(cfg.backends.items()):
            print(f"  {role:<20} {spec.get('provider','mock')}/"
                  f"{spec.get('model','mock')}")
        return

    runner = GenerationRunner(cfg)
    convs = runner.run(limit=args.limit, user_name=args.user_name)
    print(f"generated {len(convs)} conversations -> "
          f"{cfg.output_dir}/{cfg.arch}/{cfg.run_name}")
    print(f"cache: {runner.cache.stats()}")


if __name__ == "__main__":
    main()
