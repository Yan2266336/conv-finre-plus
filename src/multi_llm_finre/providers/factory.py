from __future__ import annotations

from ..schemas import ModelConfig
from .anthropic_provider import AnthropicProvider
from .google_provider import GoogleGenAIProvider
from .local_transformers_provider import LocalTransformersProvider
from .mock_provider import MockProvider
from .openai_compatible_provider import OpenAICompatibleProvider
from .openai_provider import OpenAIProvider


def build_provider(cfg: ModelConfig):
    if cfg.provider == "openai":
        return OpenAIProvider(
            model_name=cfg.model,
            generation=cfg.generation,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            extra_headers=cfg.extra_headers,
        )
    if cfg.provider == "anthropic":
        return AnthropicProvider(
            model_name=cfg.model,
            generation=cfg.generation,
            api_key=cfg.api_key,
        )
    if cfg.provider == "google_genai":
        return GoogleGenAIProvider(
            model_name=cfg.model,
            generation=cfg.generation,
            api_key=cfg.api_key,
        )
    if cfg.provider == "openai_compatible":
        if not cfg.base_url:
            raise ValueError("openai_compatible provider requires base_url")
        return OpenAICompatibleProvider(
            model_name=cfg.model,
            generation=cfg.generation,
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            extra_headers=cfg.extra_headers,
        )
    if cfg.provider == "local_transformers":
        return LocalTransformersProvider(
            model_name=cfg.model,
            generation=cfg.generation,
            device_map=cfg.hf_device_map,
            torch_dtype=cfg.hf_dtype,
            trust_remote_code=cfg.trust_remote_code,
        )
    if cfg.provider == "mock":
        return MockProvider(
            model_name=cfg.model,
            generation=cfg.generation,
        )
    raise ValueError(f"Unsupported provider: {cfg.provider}")
