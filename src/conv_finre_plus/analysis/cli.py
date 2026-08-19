from __future__ import annotations

import argparse

from ..common.config import load_analysis_config
from .runner import AnalysisRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Conv-FinRe+ analyses over harness output."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_analysis_config(args.config)
    manifest = AnalysisRunner(cfg).run()

    print(f"ran {manifest['rqs_run']} -> {cfg.output_dir}/{cfg.run_name}")
    print(f"  {len(manifest['files'])} artefact(s) written")
    for model, rate in sorted(manifest.get("valid_rate_by_model", {}).items()):
        flag = "" if rate > 0.99 else "   <-- invalid responses"
        print(f"  valid rate {model:<45} {rate:.3f}{flag}")


if __name__ == "__main__":
    main()
