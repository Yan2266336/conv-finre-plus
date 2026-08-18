from __future__ import annotations

from typing import Dict, Optional

from ..schemas import GenerationConfig
from .base import BaseLLMProvider


class OpenAICompatibleProvider(BaseLLMProvider):
    def __init__(
        self,
        model_name: str,
        generation: GenerationConfig,
        base_url: str,
        api_key: str | None = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        super().__init__(model_name=model_name, generation=generation)
        try:
            from openai import OpenAI
        except Exception as e:
            raise ImportError("openai package is required for provider='openai_compatible'. Install it with `pip install openai`.") from e

        self.client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url, default_headers=extra_headers or None)

    def generate(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict] = None) -> str:
        kwargs = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.generation.temperature,
            "max_tokens": self.generation.max_output_tokens,
            "timeout": self.generation.timeout_seconds,
        }
        if self.generation.top_p is not None:
            kwargs["top_p"] = self.generation.top_p
        if response_format and response_format.get("type") == "json_schema":
            kwargs["response_format"] = response_format
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""
