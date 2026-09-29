"""YAML configuration for Conv-FinRe+ runs."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _resolve_env(value: Any) -> Any:
    """Expand a whole-value ${VAR} reference from the environment.

    Configs name their secrets rather than inlining them, so a config file can
    be committed. A missing variable raises here rather than surfacing later as
    an authentication error from a provider.
    """
    if isinstance(value, dict):
        return {k: _resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env(v) for v in value]
    if not isinstance(value, str):
        return value
    if not _ENV_PATTERN.search(value):
        return value

    # Substituted wherever it appears, not only as the whole value: a
    # machine-specific path is a root from the environment plus a fixed tail,
    # and `${ROOT}/conv_finre` is the shape that actually occurs.
    def _one(match: "re.Match") -> str:
        name = match.group(1)
        resolved = os.getenv(name)
        if resolved is None:
            raise ValueError(
                f"config references ${{{name}}} but that environment variable "
                f"is not set; put it in .env or export it"
            )
        return resolved

    return _ENV_PATTERN.sub(_one, value)


def _load_yaml(path: str | Path) -> Dict[str, Any]:
    from multi_llm_finre.env import load_dotenv_file

    load_dotenv_file()
    return _resolve_env(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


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
    return GenerationRunConfig.model_validate(_load_yaml(path))


class DatasetRunConfig(BaseModel):
    run_name: str
    questionnaire_path: str
    market_json_path: str
    output_dir: str = "outputs/cfp_datasets"

    conversations_dir: Optional[str] = None
    legacy_user_conversation_dir: Optional[str] = None

    conditions: List[Dict[str, Any]] = Field(default_factory=list)
    # Where an `informed_prior` condition gets its prior. The default is
    # behavioural: self-reported risk attitude is an unreliable proxy for how
    # someone actually trades, so it does not feed the labels.
    prior_source: str = "population_loo"
    max_conditions: int = 200
    max_steps: int = 23

    @model_validator(mode="after")
    def _needs_a_source(self) -> "DatasetRunConfig":
        if not self.conversations_dir and not self.legacy_user_conversation_dir:
            raise ValueError("set conversations_dir or legacy_user_conversation_dir")
        return self


def load_dataset_config(path: str | Path) -> DatasetRunConfig:
    return DatasetRunConfig.model_validate(_load_yaml(path))


class AnalysisRunConfig(BaseModel):
    run_name: str
    output_dir: str = "results"

    harness_roots: Dict[str, str] = Field(default_factory=dict)
    market_json_path: str
    trajectories_dir: str
    questionnaire_path: str

    gain: str = "exp_k3"
    reference: str = "revealed"
    metric: str = "uNDCG"
    # RQ4 reports capability under one condition; RQ5 compares across them.
    primary_condition: Optional[str] = None
    models: Optional[List[str]] = None
    rqs: List[str] = Field(default_factory=lambda: ["rq1"])
    risk_scores_from_questionnaire: bool = True
    h_values: List[int] = Field(default_factory=lambda: [5, 10, 20])
    n_synth: int = 10
    seed: int = 0
    max_steps: int = 23
    # RQ2: simulated episodes and the platform market they were run on.
    simulation_root: Optional[str] = None
    platform_market_path: Optional[str] = None
    rq2_judge: bool = False


def load_analysis_config(path: str | Path) -> AnalysisRunConfig:
    return AnalysisRunConfig.model_validate(_load_yaml(path))
