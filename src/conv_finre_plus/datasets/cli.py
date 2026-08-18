from __future__ import annotations

import argparse

from ..common.config import load_dataset_config
from .runner import DatasetRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Conv-FinRe+ evaluation datasets from canonical conversations."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_dataset_config(args.config)
    manifest = DatasetRunner(cfg).run()

    valid = [e for e in manifest["conditions"] if e["valid"]]
    invalid = [e for e in manifest["conditions"] if not e["valid"]]
    print(f"{len(valid)} condition(s) written to {cfg.output_dir}/{cfg.run_name}")
    for entry in valid:
        print(f"  {entry['file']}  ({entry['n_records']} records)")
    for entry in invalid:
        print(f"  REJECTED {entry['condition']['history']}: "
              f"{entry['leakage_violations']} leakage violation(s)")


if __name__ == "__main__":
    main()
