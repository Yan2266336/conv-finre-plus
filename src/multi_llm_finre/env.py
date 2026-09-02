from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

# src/multi_llm_finre/env.py -> src/multi_llm_finre -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _ancestors(start: Path) -> Iterable[Path]:
    here = Path(start).resolve()
    return [here, *here.parents]


def find_dotenv(start: Optional[str | Path] = None) -> Optional[Path]:
    """The .env this project should use, from wherever a run was started.

    Looked for beside the working directory and every directory above it, then
    beside the package itself. A job submitted from a subdirectory, or handed to
    a scheduler that starts it somewhere else entirely, finds the same file as a
    run from the project root -- so a key is written down once and works
    everywhere, rather than being found or missed depending on the cwd.
    """
    for directory in _ancestors(Path(start) if start is not None else Path.cwd()):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    fallback = PROJECT_ROOT / ".env"
    return fallback if fallback.is_file() else None


def project_root(start: Optional[str | Path] = None) -> Path:
    """What a relative path in a config or a default is relative to.

    The nearest directory above the run that looks like this checkout. Without
    it, a path such as ``data/questionnaires/pseudonym_map.json`` means a
    different file -- usually no file -- for a run started one level down.
    """
    for directory in _ancestors(Path(start) if start is not None else Path.cwd()):
        if (directory / ".env").is_file() or (directory / ".git").exists():
            return directory
    return PROJECT_ROOT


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
    env_path = Path(path) if path is not None else find_dotenv()
    if env_path is None:
        return None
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
