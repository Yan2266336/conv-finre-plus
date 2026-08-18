"""YAML configuration for Conv-FinRe+ runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import BaseModel, Field


class GenerationRunConfig(BaseModel):
    run_name: str
    questionnaire_path: str
    trajectories_dir: str
    market_json_path: str
    output_dir: str = "outputs/cfp"
    cache_dir: str = ".cache/cfp"

    arch: str = "multi_agent"
    mode: str = "realization"
    pref_protocol: str = "oracle"
    pref_sign: str = "constrained"
    utility_model: str = "primary"
    max_steps: int = 23
    max_regenerations: int = 2

    backends: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


def load_generation_config(path: str | Path) -> GenerationRunConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return GenerationRunConfig.model_validate(data)
