"""YAML configuration for Conv-FinRe+ runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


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
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return DatasetRunConfig.model_validate(data)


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


def load_analysis_config(path: str | Path) -> AnalysisRunConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return AnalysisRunConfig.model_validate(data)
