"""Azure AI Foundry hosts Claude at the Anthropic-native path with Azure
auth. The client is the Anthropic SDK with three things swapped: base_url,
the api-key header, and the api-version query parameter. These tests fake
the SDK to check that each swap actually happens, without a network call.
"""
from __future__ import annotations

import sys
import types

import pytest

from cfp_eval.backends.factory import build_backend


class _FakeMessages:
    def create(self, **kwargs):  # pragma: no cover - never called here
        raise AssertionError("no request should be sent in these tests")


class _FakeAnthropic:
    """Records the constructor kwargs so a test can assert on them."""

    last: "dict | None" = None

    def __init__(self, **kwargs):
        _FakeAnthropic.last = kwargs
        self.messages = _FakeMessages()


@pytest.fixture
def fake_anthropic(monkeypatch):
    module = types.ModuleType("anthropic")
    module.Anthropic = _FakeAnthropic
    monkeypatch.setitem(sys.modules, "anthropic", module)
    _FakeAnthropic.last = None
    return _FakeAnthropic


def test_foundry_kind_is_known_to_the_factory(fake_anthropic, monkeypatch):
    """`kind: azure_foundry_anthropic` reaches the right client."""
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fk_test")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "my-resource")

    backend = build_backend({"kind": "azure_foundry_anthropic",
                             "model": "claude-sonnet-4-5"})
    assert backend.name == "azure_foundry_anthropic"
    assert backend.model == "claude-sonnet-4-5"


def test_base_url_is_built_from_the_resource(fake_anthropic, monkeypatch):
    """The URL comment in env-lq62.sh is code, not aspiration."""
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fk_test")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "ai-lq62-author")

    build_backend({"kind": "azure_foundry_anthropic",
                   "model": "claude-sonnet-4-5"})
    kwargs = fake_anthropic.last
    assert kwargs["base_url"] == (
        "https://ai-lq62-author.services.ai.azure.com/anthropic")


def test_the_api_key_header_is_sent_the_way_foundry_expects(
    fake_anthropic, monkeypatch,
):
    """Foundry authenticates with `api-key`, not with `x-api-key`.

    The SDK also sends `x-api-key` on its own; sending both is harmless and
    means an OpenAI-compatible proxy in front works the same way.
    """
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fk_test")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "r")

    build_backend({"kind": "azure_foundry_anthropic", "model": "claude"})
    kwargs = fake_anthropic.last
    assert kwargs["default_headers"]["api-key"] == "fk_test"
    assert kwargs["api_key"] == "fk_test"


def test_the_api_version_reaches_the_client_as_a_query_param(
    fake_anthropic, monkeypatch,
):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fk_test")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "r")

    build_backend({"kind": "azure_foundry_anthropic", "model": "claude",
                   "api_version": "2024-10-01-preview"})
    assert fake_anthropic.last["default_query"] == {
        "api-version": "2024-10-01-preview"}


def test_api_version_absent_means_no_query_at_all(fake_anthropic, monkeypatch):
    """Foundry deployments that do not need it get no `api-version` sent."""
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fk_test")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "r")

    build_backend({"kind": "azure_foundry_anthropic", "model": "claude"})
    assert fake_anthropic.last["default_query"] is None


def test_a_base_url_override_wins_over_the_resource(
    fake_anthropic, monkeypatch,
):
    """A proxy (LiteLLM, APIM) is reached by naming it directly.

    Without this, the resource env has to be set even when the URL it would
    build is not the one the request should go to.
    """
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fk_test")
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_RESOURCE", raising=False)

    build_backend({"kind": "azure_foundry_anthropic", "model": "claude",
                   "base_url": "https://gateway.internal/anthropic"})
    assert fake_anthropic.last["base_url"] == (
        "https://gateway.internal/anthropic")


def test_a_missing_key_is_named_in_the_error(fake_anthropic, monkeypatch):
    """The variable name in the error is the one to fill in."""
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)

    with pytest.raises(ValueError, match="ANTHROPIC_FOUNDRY_API_KEY"):
        build_backend({"kind": "azure_foundry_anthropic", "model": "claude"})


def test_a_missing_resource_is_named_too(fake_anthropic, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fk_test")
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_RESOURCE", raising=False)

    with pytest.raises(ValueError, match="ANTHROPIC_FOUNDRY_RESOURCE"):
        build_backend({"kind": "azure_foundry_anthropic", "model": "claude"})


def test_a_custom_key_variable_is_read_from_the_environment(
    fake_anthropic, monkeypatch,
):
    """A shared Foundry resource with per-team keys can name its own env var."""
    monkeypatch.setenv("TEAM_FOUNDRY_KEY", "team_key_123")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "shared-resource")

    build_backend({"kind": "azure_foundry_anthropic", "model": "claude",
                   "api_key_env": "TEAM_FOUNDRY_KEY"})
    assert fake_anthropic.last["api_key"] == "team_key_123"


def test_request_extras_do_not_reach_the_constructor(fake_anthropic, monkeypatch):
    """`max_tokens` and `extra` describe the call, not the connection.

    The factory strips them before construction; a backend that took them as
    kwargs would fail with `unexpected keyword argument`. This is the same
    contract the other backends already meet -- see
    test_a_per_model_budget_does_not_leak_into_the_backend_spec.
    """
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fk_test")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "r")

    backend = build_backend({"kind": "azure_foundry_anthropic",
                             "model": "claude", "max_tokens": 8192,
                             "extra": {"top_k": 1}})
    assert backend.model == "claude"
