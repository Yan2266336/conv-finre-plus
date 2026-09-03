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

    # How the conversation reaches the model. "prompt" sends it as one user
    # turn, flattened with each speaker named -- byte-identical whatever the
    # vendor, which is what makes cross-provider scores comparable. "messages"
    # sends chat turns instead, with the transcript's `advisor` role mapped to
    # `assistant`; no provider accepts `advisor` itself.
    prompt_form: str = "prompt"

    # Where results may be published, if asked. Never published unless the
    # run says so: an upload cannot be taken back.
    hub: Dict[str, Any] = Field(default_factory=dict)


def load_eval_config(path: str | Path) -> EvalRunConfig:
    """Read a run config, with the project's .env already in the environment.

    Keys and tokens live in .env and nowhere else, so a config file carries the
    name of a variable and can be committed. The file is located by searching
    upwards from the run rather than assumed to be in the working directory,
    which is what lets the same config work from a shell and from sbatch.
    """
    from multi_llm_finre.env import load_dotenv_file

    load_dotenv_file()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return EvalRunConfig(**_resolve(raw))
