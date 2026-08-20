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
        kwargs = {
            "model": self.model_name,
            "max_tokens": self.generation.max_output_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "timeout": self.generation.timeout_seconds,
        }
        if self.generation.temperature is not None:
            kwargs["temperature"] = self.generation.temperature
        # Newer models think before answering and bill it against max_tokens.
        # A role that just writes three lines does not need that, and paying
        # for it means budgeting for two answers instead of one.
        if str(self.generation.reasoning_effort or "").lower() in {
            "none", "off", "disabled",
        }:
            kwargs["thinking"] = {"type": "disabled"}
        msg = self.client.messages.create(**kwargs)
        texts = []
        for block in msg.content:
            txt = getattr(block, "text", None)
            if txt:
                texts.append(txt)
        out = "".join(texts)
        if not out.strip():
            # Thinking blocks are billed against max_tokens, so a budget sized
            # for the answer alone comes back with no text block at all.
            # Returning "" here makes that surface as a parse error several
            # layers up, which points at the wrong thing entirely.
            details = getattr(msg.usage, "output_tokens_details", None)
            thinking = getattr(details, "thinking_tokens", None)
            raise RuntimeError(
                f"{self.model_name} returned no text "
                f"(stop_reason={msg.stop_reason}, "
                f"max_tokens={self.generation.max_output_tokens}, "
                f"thinking_tokens={thinking}, "
                f"blocks={[getattr(b, 'type', '?') for b in msg.content]}). "
                "If this model thinks before answering, raise "
                "max_output_tokens: the thinking is charged against the same "
                "budget."
            )
        return out
