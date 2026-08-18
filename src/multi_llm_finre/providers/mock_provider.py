from __future__ import annotations

from typing import Dict, Optional

from ..schemas import GenerationConfig
from .base import BaseLLMProvider


class MockProvider(BaseLLMProvider):
    def __init__(self, model_name: str, generation: GenerationConfig):
        super().__init__(model_name=model_name, generation=generation)

    def generate(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict] = None) -> str:
        role_hint = system_prompt.lower()
        if "exactly 4 lines" in system_prompt.lower() or "onboarding interview" in user_prompt.lower():
            return (
                "advisor: Thanks for joining. Tell me a bit about your current life and how investing fits into it.\n"
                "user: I want my investing decisions to feel purposeful, but I still worry about making the wrong move.\n"
                "advisor: How stable does your financial cushion feel right now, and what are your main goals?\n"
                "user: I think about safety first, but I also do not want to miss opportunities when the market moves."
            )
        if "rational utility advisor" in role_hint:
            return "From a balanced risk and return perspective, I would lean toward MRK because it looks steadier for your profile right now."
        if "market momentum advisor" in role_hint:
            return "Recent price action looks strongest in TSLA, so I would lean into that trend while the momentum remains supportive."
        if "risk sensitivity advisor" in role_hint:
            return "If downside protection matters most today, PG looks like the calmer choice with a more defensive profile."
        return "I hear the tradeoff. I am going with MRK because it feels more consistent with my comfort level right now."
