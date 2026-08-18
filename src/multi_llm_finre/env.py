from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# src/multi_llm_finre/env.py -> src/multi_llm_finre -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser: KEY=VALUE per line, # comments, optional quotes.

    Used as a fallback so the package works without python-dotenv installed.
    """
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def load_dotenv_file(path: Optional[str | Path] = None, *, override: bool = False) -> Optional[Path]:
    """Load API keys from a .env file into os.environ.

    Existing environment variables win unless ``override`` is set, so an explicit
    ``export OPENAI_API_KEY=...`` in the shell still takes precedence.

    Returns the path that was loaded, or None if no .env file was found.
    """
    env_path = Path(path) if path is not None else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        if path is not None:
            raise FileNotFoundError(f"env file not found: {env_path}")
        return None

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(env_path, override=override)
    except ImportError:
        for key, value in _parse_dotenv(env_path).items():
            if override or key not in os.environ:
                os.environ[key] = value

    return env_path
