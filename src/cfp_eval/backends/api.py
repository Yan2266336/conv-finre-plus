"""API-served models: OpenAI, anything OpenAI-compatible, and Anthropic.

DeepSeek, Together, vLLM's own server and most hosted endpoints speak the
OpenAI chat API, so they are the same backend with a different base_url.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from .base import GenerationParams

# A 429 usually means slow down, but it also carries "you are out of credit",
# which no amount of backing off will fix.
_TRANSIENT = ("rate limit", "overloaded", "unavailable", "timeout", "timed out",
              "try again", "500", "502", "503", "504", "529", "connection")
_PERMANENT = ("insufficient_quota", "credit_balance_exhausted", "billing",
              "no credits remaining", "invalid api key", "authentication")


def _is_transient(error: Exception) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    if any(m in text for m in _PERMANENT):
        return False
    return any(m in text for m in _TRANSIENT) or "429" in text


def _with_retries(call, attempts: int = 5, base_delay: float = 2.0) -> str:
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as error:  # noqa: BLE001 - vendor SDKs differ
            if attempt == attempts or not _is_transient(error):
                raise
            time.sleep(base_delay * (2 ** (attempt - 1)))
    raise AssertionError("unreachable")


class OpenAICompatibleBackend:
    """OpenAI and every endpoint that speaks its chat API."""

    def __init__(
        self,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: Optional[str] = None,
        concurrency: int = 8,
        name: Optional[str] = None,
    ) -> None:
        from openai import OpenAI

        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"{api_key_env} is not set")
        self.client = OpenAI(api_key=key, base_url=base_url)
        self.model = model
        self.name = name or ("openai" if base_url is None else "openai_compatible")
        self.concurrency = concurrency

    def _one(self, messages: List[Dict[str, str]], params: GenerationParams) -> str:
        kwargs: Dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": params.max_tokens,
        }
        # Newer models reject temperature outright, so a config can leave it
        # unset rather than the backend guessing which ones those are.
        if params.temperature is not None:
            kwargs["temperature"] = params.temperature
        if params.top_p is not None and params.top_p != 1.0:
            kwargs["top_p"] = params.top_p
        kwargs.update(params.extra)

        def call() -> str:
            response = self.client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""

        return _with_retries(call)

    def generate(
        self, batch: List[List[Dict[str, str]]], params: GenerationParams
    ) -> List[str]:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda m: self._one(m, params), batch))


class AnthropicBackend:
    """Claude. Its system prompt is a parameter, not a message."""

    def __init__(
        self,
        model: str,
        api_key_env: str = "ANTHROPIC_API_KEY",
        concurrency: int = 4,
        name: str = "anthropic",
    ) -> None:
        from anthropic import Anthropic

        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"{api_key_env} is not set")
        self.client = Anthropic(api_key=key)
        self.model = model
        self.name = name
        self.concurrency = concurrency

    def _one(self, messages: List[Dict[str, str]], params: GenerationParams) -> str:
        system = "\n\n".join(
            m["content"] for m in messages if m.get("role") == "system")
        turns = [m for m in messages if m.get("role") != "system"]
        kwargs: Dict[str, object] = {
            "model": self.model,
            "max_tokens": params.max_tokens,
            "messages": turns,
        }
        if system:
            kwargs["system"] = system
        if params.temperature is not None:
            kwargs["temperature"] = params.temperature
        kwargs.update(params.extra)

        def call() -> str:
            message = self.client.messages.create(**kwargs)
            return "".join(
                getattr(b, "text", "") for b in message.content
                if getattr(b, "text", None)
            )

        return _with_retries(call)

    def generate(
        self, batch: List[List[Dict[str, str]]], params: GenerationParams
    ) -> List[str]:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda m: self._one(m, params), batch))
