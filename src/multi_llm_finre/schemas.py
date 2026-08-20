from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


ProviderName = Literal[
    "openai",
    "anthropic",
    "google_genai",
    "openai_compatible",
    "local_transformers",
    "mock",
]

RoleName = Literal[
    "rational_utility_advisor",
    "market_momentum_advisor",
    "risk_sensitivity_advisor",
    "user",
]


class GenerationConfig(BaseModel):
    # Nullable: some newer models reject the parameter outright, so a
    # config can set `temperature: null` to leave it off the request.
    temperature: Optional[float] = 0.2
    max_output_tokens: int = 600
    timeout_seconds: int = 180
    top_p: Optional[float] = None
    reasoning_effort: Optional[str] = None
    verbosity: Optional[str] = None
    seed: Optional[int] = None


class ModelConfig(BaseModel):
    provider: ProviderName
    model: str
    # secret resolution happens in config.py; providers consume resolved api_key only
    api_key: Optional[str] = None
    # backward compatible with older configs
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    extra_headers: Dict[str, str] = Field(default_factory=dict)

    # local HF options
    hf_device_map: str = "auto"
    hf_dtype: str = "auto"
    trust_remote_code: bool = False


class AgentConfig(BaseModel):
    role_name: RoleName
    model: ModelConfig


class RunConfig(BaseModel):
    run_name: str = "multi_llm_conv_finre"
    questionnaire_excel_path: str
    summaries_dir: str
    output_dir: str

    # Optional. Preferred if available.
    stock_json_path: Optional[str] = None

    # Batch control
    max_steps: int = 23
    start_index: int = 0
    recent_history_window: int = 4
    parallel_advisors: bool = True
    save_history: bool = True
    enforce_user_ground_truth_choice: bool = True

    # Fallback market reconstruction
    allow_market_reconstruction_from_summaries: bool = True
    market_warmup_pad_days: int = 7

    agents: Dict[str, AgentConfig]


class UserCase(BaseModel):
    user_id: str
    name: str
    questionnaire: Dict[str, Any]
    run_summary_path: str
    run_summary: Dict[str, Any]


class CalibratedDNA(BaseModel):
    lambda_value: float
    gamma_value: float
    hit_rate: float


class AdvisorResponse(BaseModel):
    advisor_message: str
    suggested_asset: Optional[str] = None
    confidence: Optional[float] = None
    raw_text: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    finish_reason: Optional[str] = None


class UserResponse(BaseModel):
    user_message: str
    chosen_asset: Optional[str] = None
    confidence: Optional[float] = None
    raw_text: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    finish_reason: Optional[str] = None


class StepDialogue(BaseModel):
    step: int
    date: str
    market_snapshot: Dict[str, Dict[str, Any]]
    internal_ground_truth_rankings: Dict[str, List[str]]
    advisor_panel: Dict[str, Dict[str, Any]]
    user_turn: Dict[str, Any]
    feedback: str


class UserConversationResult(BaseModel):
    user_id: str
    user_name: str
    calibrated_dna: Dict[str, float]
    onboarding_history: List[Dict[str, Any]]
    step_dialogues: List[StepDialogue]
    source_run_summary_path: str
