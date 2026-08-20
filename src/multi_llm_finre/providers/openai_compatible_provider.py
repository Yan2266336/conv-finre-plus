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
            "max_tokens": self.generation.max_output_tokens,
            "timeout": self.generation.timeout_seconds,
        }
        if self.generation.temperature is not None:
            kwargs["temperature"] = self.generation.temperature
        if self.generation.top_p is not None:
            kwargs["top_p"] = self.generation.top_p
        if response_format and response_format.get("type") == "json_schema":
            kwargs["response_format"] = response_format
        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        content = choice.message.content or ""
        if not content.strip():
            # Reasoning models bill their thinking against max_tokens, so a
            # budget sized for the answer alone comes back empty. Returning ""
            # here makes that surface as a parse error several layers up, which
            # points at the wrong thing entirely.
            usage = getattr(response, "usage", None)
            details = getattr(usage, "completion_tokens_details", None)
            reasoning = getattr(details, "reasoning_tokens", None)
            raise RuntimeError(
                f"{self.model_name} returned no content "
                f"(finish_reason={choice.finish_reason}, "
                f"max_tokens={self.generation.max_output_tokens}, "
                f"reasoning_tokens={reasoning}). "
                "If this is a reasoning model, raise max_output_tokens: the "
                "thinking tokens are charged against the same budget."
            )
        return content
