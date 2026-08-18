from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from .providers.factory import build_provider
from .schemas import AgentConfig


@dataclass
class Agent:
    role_name: str
    provider_name: str
    model_name: str
    provider: object

    @classmethod
    def from_config(cls, cfg: AgentConfig) -> "Agent":
        provider = build_provider(cfg.model)
        return cls(
            role_name=cfg.role_name,
            provider_name=cfg.model.provider,
            model_name=cfg.model.model,
            provider=provider,
        )

    def generate(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict] = None) -> str:
        return self.provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_format=response_format,
        )
