from __future__ import annotations

import argparse

from .config import load_run_config
from .env import load_dotenv_file
from .simulator import MultiLLMConvFinRESimulator


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-LLM Conv-FinRe dialogue generator.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument("--user-name", default=None, help="Run only one named user.")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of users.")
    parser.add_argument(
        "--env-file",
        default=None,
        help="Path to a .env file with API keys. Defaults to .env at the project root.",
    )
    args = parser.parse_args()

    load_dotenv_file(args.env_file)
    cfg = load_run_config(args.config)
    simulator = MultiLLMConvFinRESimulator(cfg)
    results = simulator.run(user_name=args.user_name, limit=args.limit)
    print(f"Generated conversations for {len(results)} users.")


if __name__ == "__main__":
    main()
