"""API-served models: OpenAI, anything OpenAI-compatible, Anthropic, and
Anthropic on Azure AI Foundry.

DeepSeek, Together, vLLM's own server and most hosted endpoints speak the
OpenAI chat API, so they are the same backend with a different base_url.
Foundry serves Claude at the Anthropic-native path with Azure-style auth, so
it is the Anthropic client with base_url and a header swapped rather than a
separate SDK.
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


def _foundry_base_url(resource: str) -> str:
    return f"https://{resource}.services.ai.azure.com/anthropic"


def _anthropic_native_params(create_fn) -> set:
    """Which sampling params the installed Anthropic SDK takes at the top level.

    Anthropic SDK 1.x dropped ``temperature`` and ``top_p`` from the typed
    Messages API surface -- they now go via ``extra_body`` and land in the
    same JSON payload the HTTP endpoint has always accepted. Older SDKs still
    accept them as top-level kwargs. Rather than pin an SDK version, ask the
    signature and route each value where it fits, so a call works either way.
    """
    import inspect

    try:
        return set(inspect.signature(create_fn).parameters)
    except (TypeError, ValueError):
        return set()


class AzureFoundryAnthropicBackend:
    """Claude models served on Azure AI Foundry.

    Foundry hosts the Anthropic Messages API under
    ``https://<resource>.services.ai.azure.com/anthropic``, authenticates with
    an ``api-key`` header rather than ``x-api-key``, and expects the Azure
    ``api-version`` query parameter. The rest of the request is the same shape
    the Anthropic SDK sends anywhere else, so the same client works with three
    parameters swapped.

    ``model`` is the deployment name in the Foundry resource, not an
    ``anthropic.com`` model id: it is what the deployment was called when it
    was created (e.g. ``claude-sonnet-4-5``).
    """

    def __init__(
        self,
        model: str,
        api_key_env: str = "ANTHROPIC_FOUNDRY_API_KEY",
        resource_env: str = "ANTHROPIC_FOUNDRY_RESOURCE",
        resource: Optional[str] = None,
        base_url: Optional[str] = None,
        api_version: Optional[str] = None,
        concurrency: int = 4,
        name: str = "azure_foundry_anthropic",
    ) -> None:
        from anthropic import Anthropic

        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"{api_key_env} is not set")
        if base_url is None:
            resource = resource or os.environ.get(resource_env)
            if not resource:
                raise ValueError(
                    f"{resource_env} is not set and no base_url was given; "
                    "one of them has to say which Foundry resource to reach"
                )
            base_url = _foundry_base_url(resource)

        # Foundry expects `api-key`; the SDK sends `x-api-key` from `api_key`.
        # Sending both is harmless and means the same code works if a proxy in
        # front of Foundry (LiteLLM, APIM) speaks native Anthropic instead.
        default_headers = {"api-key": key}
        default_query = {"api-version": api_version} if api_version else None

        self.client = Anthropic(
            api_key=key, base_url=base_url,
            default_headers=default_headers, default_query=default_query,
        )
        self.model = model
        self.name = name
        self.concurrency = concurrency
        self._native = _anthropic_native_params(self.client.messages.create)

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
        # Sampling params: Fable 5 / Opus 5 / Opus 4.8 / 4.7 / Sonnet 5 removed
        # temperature and top_p from both the typed SDK surface *and* the wire
        # (a 400 says so, even when routed through extra_body). Send them only
        # when the SDK's typed signature actually accepts them; otherwise skip
        # -- the current-generation models are effectively deterministic at
        # low effort and there is no HTTP escape hatch. A model that needs
        # explicit sampling can still receive it via the model's `extra` field.
        if "temperature" in self._native and params.temperature is not None:
            kwargs["temperature"] = params.temperature
        if ("top_p" in self._native and params.top_p is not None
                and params.top_p != 1.0):
            kwargs["top_p"] = params.top_p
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
