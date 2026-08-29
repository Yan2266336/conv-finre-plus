"""Canonical data contracts shared by every Conv-FinRe+ layer."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = "cfp-1"

SourceKind = Literal[
    "human", "claude_code", "codex", "openclaw", "deepseek_harness"
]
GenerationArch = Literal["multi_agent", "single_agent"]
GenerationMode = Literal["realization", "simulation"]
ChoiceSource = Literal["human_ground_truth", "simulated"]
PreferenceProtocol = Literal[
    "prefix_only", "questionnaire_only", "informed_prior", "oracle"
]
PreferenceSign = Literal["constrained", "free"]


class SnapshotEntry(BaseModel):
    """Per-ticker market features for one decision step."""

    mu: float
    var: float
    mdd: float
    ret_7d: float
    vol: float
    current_price: float
    price_trend: List[float]

    @field_validator("price_trend")
    @classmethod
    def _non_empty(cls, v: List[float]) -> List[float]:
        if not v:
            raise ValueError("price_trend must not be empty")
        return v


class PreferenceEstimate(BaseModel):
    protocol: PreferenceProtocol
    sign: PreferenceSign
    lambda_value: float
    gamma_value: float
    n_evidence_steps: int = 0


class AdvisorTurn(BaseModel):
    msg: str
    rank: List[str]

    @field_validator("rank")
    @classmethod
    def _no_duplicates(cls, v: List[str]) -> List[str]:
        if len(set(v)) != len(v):
            raise ValueError("rank must not contain duplicate tickers")
        return v


class AdvisorPanel(BaseModel):
    utility_advisor: AdvisorTurn
    momentum_advisor: AdvisorTurn
    safety_advisor: AdvisorTurn


class UserTurn(BaseModel):
    msg: str
    choice: str
    choice_source: ChoiceSource


class CriticReport(BaseModel):
    violations: List[str] = Field(default_factory=list)
    n_regenerations: int = 0


class RoleCall(BaseModel):
    role: str
    provider: str
    model: str
    evidence_hash: str


class StepRecord(BaseModel):
    step: int
    date: str
    market_snapshot: Dict[str, SnapshotEntry]
    preference_used_in_generation: PreferenceEstimate
    advisor_panel: AdvisorPanel
    user_turn: UserTurn
    critic: CriticReport = Field(default_factory=CriticReport)
    provenance: List[RoleCall] = Field(default_factory=list)


class SourceInfo(BaseModel):
    kind: SourceKind
    run_idx: int = 0


class HarnessInfo(BaseModel):
    name: str
    version: Optional[str] = None
    model: Optional[str] = None
    settings: Dict[str, Any] = Field(default_factory=dict)
    executed_at: Optional[str] = None


class GenerationInfo(BaseModel):
    arch: GenerationArch
    mode: GenerationMode
    config_fingerprint: str
    # Identifies the run that produced this conversation. The fingerprint
    # covers the config, not the code, so two runs of the same YAML under
    # different code share it -- which is how a stopped re-run left seven
    # participants generated under one version of the guards sitting beside
    # thirty-five generated under another, with a RUN_CONFIG describing only
    # the second. `conversations_share_one_run` is the check for that.
    run_id: str = ""
    harness: Optional[HarnessInfo] = None


class MarketInfo(BaseModel):
    tape_id: str
    regime: str = "base"
    candidates: List[str]


class Conversation(BaseModel):
    schema_version: str = SCHEMA_VERSION
    user_id: str
    user_name: str
    source: SourceInfo
    generation: GenerationInfo
    market: MarketInfo
    onboarding: List[Dict[str, str]]
    steps: List[StepRecord]
