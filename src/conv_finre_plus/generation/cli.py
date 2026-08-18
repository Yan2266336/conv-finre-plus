from __future__ import annotations

import argparse

from ..common.config import load_generation_config
from .runner import GenerationRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Conv-FinRe+ canonical conversations."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--user-name", default=None)
    args = parser.parse_args()

    cfg = load_generation_config(args.config)
    runner = GenerationRunner(cfg)
    convs = runner.run(limit=args.limit, user_name=args.user_name)
    print(f"generated {len(convs)} conversations -> {cfg.output_dir}/{cfg.run_name}")
    print(f"cache: {runner.cache.stats()}")


if __name__ == "__main__":
    main()
