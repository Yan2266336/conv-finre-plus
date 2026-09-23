"""Build a backend from a config block, and answer what a model needs to run.

A locally served model and a hosted one are the same client once a server is
up, so `sglang_served` builds the same OpenAI-compatible backend and carries
the serving details alongside for whatever starts the server. Keeping them in
one entry means the model registry is one list rather than two that drift.
"""
from __future__ import annotations

import os
from typing import Any, Dict

from .base import Backend

# Kinds whose model has to be served before the client can reach it.
SERVED_KINDS = ("sglang_served",)


def needs_server(spec: Dict[str, Any]) -> bool:
    return str(spec.get("kind", "")) in SERVED_KINDS


def serving_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """What a launcher needs in order to serve this model."""
    if not needs_server(spec):
        return {}
    serve = dict(spec.get("serve") or {})
    serve.setdefault("model_path", spec.get("model"))
    serve.setdefault("tp", 1)
    serve.setdefault("context_length", 32768)
    serve.setdefault("mem_fraction", 0.85)
    # Flags only this model needs, handed to the server verbatim. An
    # architecture the engine has no kernel for can fall back to the
    # transformers implementation this way, without the launcher growing an
    # option per model.
    serve.setdefault("extra_args", "")
    return serve


# What a request asks for, not what a connection needs. These live beside a
# model in the registry because the right value is a fact about the model --
# a reasoning model needs thousands of tokens before it answers at all -- but
# they describe the call, so a backend must never be constructed with them.
REQUEST_KEYS = ("max_tokens", "temperature", "top_p", "seed", "extra")


def build_backend(spec: Dict[str, Any]) -> Backend:
    spec = {k: v for k, v in (spec or {}).items()
            if k != "serve" and k not in REQUEST_KEYS}
    kind = spec.pop("kind", "echo")
    model = spec.pop("model", kind)

    if kind == "sglang_served":
        # The server is already up by the time this is built; it speaks the
        # OpenAI chat API, so the client is the hosted one.
        from .api import OpenAICompatibleBackend

        base_url = spec.pop("base_url", None) or os.environ.get("SGLANG_ENDPOINT")
        if not base_url:
            raise ValueError(
                "SGLANG_ENDPOINT is not set and the model has no base_url; "
                "start a server first (scripts/run_eval.sh does this for you)"
            )
        return OpenAICompatibleBackend(
            model=model, base_url=base_url, name="sglang_served",
            api_key_env=spec.pop("api_key_env", "SGLANG_API_KEY"), **spec)
    if kind == "vllm":
        from .local import VLLMBackend
        return VLLMBackend(model=model, **spec)
    if kind == "sglang":
        from .local import SGLangBackend
        return SGLangBackend(model=model, **spec)
    if kind in {"openai", "openai_compatible"}:
        from .api import OpenAICompatibleBackend
        return OpenAICompatibleBackend(model=model, name=kind, **spec)
    if kind == "anthropic":
        from .api import AnthropicBackend
        return AnthropicBackend(model=model, **spec)
    if kind == "azure_foundry_anthropic":
        from .api import AzureFoundryAnthropicBackend
        return AzureFoundryAnthropicBackend(model=model, **spec)
    if kind == "echo":
        from .local import EchoBackend
        return EchoBackend(model=model, **spec)
    raise ValueError(
        f"unknown backend kind {kind!r}; expected one of sglang_served, vllm, "
        "sglang, openai, openai_compatible, anthropic, "
        "azure_foundry_anthropic, echo"
    )
