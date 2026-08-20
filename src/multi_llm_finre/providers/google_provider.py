from __future__ import annotations

from typing import Dict, Optional

from ..schemas import GenerationConfig
from .base import BaseLLMProvider


class GoogleGenAIProvider(BaseLLMProvider):
    def __init__(
        self,
        model_name: str,
        generation: GenerationConfig,
        api_key: str | None = None,
    ):
        super().__init__(model_name=model_name, generation=generation)
        try:
            from google import genai
        except Exception as e:
            raise ImportError(
                "google-genai package is required for provider='google_genai'. Install it with `pip install google-genai`."
            ) from e

        self._genai = genai
        if not api_key:
            raise ValueError(
                "Missing API key for provider='google_genai'. Set model.api_key or model.api_key_env in the YAML config."
            )
        self.client = genai.Client(api_key=api_key)

    def generate(self, system_prompt: str, user_prompt: str, response_format: Optional[Dict] = None) -> str:
        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.generation.temperature,  # None leaves it unset
            max_output_tokens=self.generation.max_output_tokens,
            response_mime_type="text/plain",
            thinking_config=types.ThinkingConfig(thinking_level="low"),
        )
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=cfg,
        )
        return (response.text or "").strip()

        # response = self.client.models.generate_content(
        # model=self.model_name,
        # contents=user_prompt,
        # config=cfg,
        # )
    
        # text = (response.text or "").strip()
        
        # finish_reason = None
        # if getattr(response, "candidates", None):
        #     cand0 = response.candidates[0]
        #     finish_reason = getattr(cand0, "finish_reason", None)
        
        # usage_metadata = getattr(response, "usage_metadata", None)
        
        # print(
        #     f"[GoogleGenAIProvider] model={self.model_name} "
        #     f"finish_reason={finish_reason} "
        #     f"usage_metadata={usage_metadata}"
        # )
        
        # return text
