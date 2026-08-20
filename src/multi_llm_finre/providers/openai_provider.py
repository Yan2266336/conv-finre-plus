from __future__ import annotations

from typing import Dict, Optional

from ..schemas import GenerationConfig
from .base import BaseLLMProvider


class OpenAIProvider(BaseLLMProvider):
    def __init__(
        self,
        model_name: str,
        generation: GenerationConfig,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        super().__init__(model_name=model_name, generation=generation)
        try:
            from openai import OpenAI
        except Exception as e:
            raise ImportError("openai package is required for provider='openai'. Install it with `pip install openai`.") from e

        if not api_key:
            raise ValueError("Missing API key for provider='openai'. Set model.api_key or model.api_key_env in the YAML config.")
        self.client = OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)

    def _is_gpt5_family(self) -> bool:
        return self.model_name.startswith("gpt-5")

    def generate(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict] = None) -> str:
        if self._is_gpt5_family():
            request = {
                "model": self.model_name,
                "input": [
                    {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
                    {"role": "user", "content": [{"type": "input_text", "text": user_prompt}]},
                ],
                "max_output_tokens": self.generation.max_output_tokens,
                "timeout": self.generation.timeout_seconds,
            }
            if self.generation.reasoning_effort:
                request["reasoning"] = {"effort": self.generation.reasoning_effort}
            if self.generation.verbosity or response_format:
                request["text"] = {}
                if self.generation.verbosity:
                    request["text"]["verbosity"] = self.generation.verbosity
                if response_format and response_format.get("type") == "json_schema":
                    request["text"]["format"] = response_format
            response = self.client.responses.create(**request)
            return response.output_text

        chat_kwargs = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_completion_tokens": self.generation.max_output_tokens,
            "timeout": self.generation.timeout_seconds,
        }
        if self.generation.temperature is not None:
            chat_kwargs["temperature"] = self.generation.temperature
        if self.generation.top_p is not None:
            chat_kwargs["top_p"] = self.generation.top_p
        if response_format and response_format.get("type") == "json_schema":
            chat_kwargs["response_format"] = response_format
        response = self.client.chat.completions.create(**chat_kwargs)
        return response.choices[0].message.content or ""
