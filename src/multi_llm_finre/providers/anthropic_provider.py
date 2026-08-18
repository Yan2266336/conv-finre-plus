from __future__ import annotations

from typing import Dict, Optional

from ..schemas import GenerationConfig
from .base import BaseLLMProvider


class AnthropicProvider(BaseLLMProvider):
    def __init__(
        self,
        model_name: str,
        generation: GenerationConfig,
        api_key: str | None = None,
    ):
        super().__init__(model_name=model_name, generation=generation)
        try:
            from anthropic import Anthropic
        except Exception as e:
            raise ImportError("anthropic package is required for provider='anthropic'. Install it with `pip install anthropic`.") from e

        if not api_key:
            raise ValueError("Missing API key for provider='anthropic'. Set model.api_key or model.api_key_env in the YAML config.")
        self.client = Anthropic(api_key=api_key)

    def generate(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict] = None) -> str:
        msg = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.generation.max_output_tokens,
            temperature=self.generation.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            timeout=self.generation.timeout_seconds,
        )
        texts = []
        for block in msg.content:
            txt = getattr(block, "text", None)
            if txt:
                texts.append(txt)
        return "".join(texts)
