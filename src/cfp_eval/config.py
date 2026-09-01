"""Run configuration, read from YAML with ${VAR} resolved from the environment."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _resolve(value: Any) -> Any:
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _resolve(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v) for v in value]
    return value


class EvalRunConfig(BaseModel):
    run_name: str
    dataset_root: str = "outputs/cfp_datasets"
    # Substrings that select which condition files to run. Every condition for
    # every model is 14,490 prompts each, so the usual case is a few named ones.
    conditions: List[str] = Field(default_factory=list)
    output_root: str = "outputs/cfp_eval"

    models: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    temperature: Optional[float] = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: int = 0
    batch_size: int = 32
    limit: Optional[int] = None
    resume: bool = True

    # Where results may be published, if asked. Never published unless the
    # run says so: an upload cannot be taken back.
    hub: Dict[str, Any] = Field(default_factory=dict)


def load_eval_config(path: str | Path) -> EvalRunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    env = Path(".env")
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))
    return EvalRunConfig(**_resolve(raw))
