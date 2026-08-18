import subprocess

import pytest

from conv_finre_plus.generation.providers.agentic_cli import (
    HARNESS_SPECS,
    UNVERIFIED_PRESETS,
    AgenticCLIProvider,
    AgenticCLISpec,
    HarnessUnavailable,
    load_harness_specs,
)


def _fake_runner(stdout="", returncode=0, stderr=""):
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)
    return run


def test_preset_specs_cover_every_agentic_source():
    assert set(HARNESS_SPECS) == {
        "claude_code", "codex", "openclaw", "deepseek_harness"
    }


def test_every_preset_command_carries_the_prompt_placeholder():
    for name, spec in HARNESS_SPECS.items():
        assert "{prompt}" in spec.command, name


def test_unverified_presets_are_declared():
    """Presets whose real invocation is still a guess must be flagged."""
    assert UNVERIFIED_PRESETS <= set(HARNESS_SPECS)
    assert "claude_code" not in UNVERIFIED_PRESETS


def test_yaml_override_replaces_a_preset_command():
    specs = load_harness_specs({
        "deepseek_harness": {
            "command": ["deepseek", "chat", "--prompt", "{prompt}"],
            "version_command": ["deepseek", "--version"],
            "timeout_seconds": 600,
        }
    })
    spec = specs["deepseek_harness"]
    assert spec.command == ["deepseek", "chat", "--prompt", "{prompt}"]
    assert spec.timeout_seconds == 600
    # untouched presets survive
    assert specs["claude_code"] == HARNESS_SPECS["claude_code"]


def test_yaml_override_can_define_a_brand_new_harness():
    specs = load_harness_specs({
        "my_agent": {"command": ["myagent", "{prompt}"]}
    })
    assert specs["my_agent"].command == ["myagent", "{prompt}"]
    assert specs["my_agent"].timeout_seconds == 300


def test_yaml_override_rejects_a_command_without_the_placeholder():
    with pytest.raises(ValueError, match="placeholder"):
        load_harness_specs({"broken": {"command": ["tool", "run"]}})


def test_yaml_override_rejects_a_new_harness_without_a_command():
    with pytest.raises(ValueError, match="needs a 'command'"):
        load_harness_specs({"nameless": {"timeout_seconds": 60}})


def test_prompt_placeholder_is_substituted():
    seen = {}

    def run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    spec = AgenticCLISpec(name="t", command=["mytool", "-p", "{prompt}"])
    provider = AgenticCLIProvider(spec, runner=run)
    assert provider.generate("hello world") == "ok"
    assert seen["cmd"] == ["mytool", "-p", "hello world"]


def test_non_zero_exit_during_generation_raises_with_stderr():
    """The probe succeeds; only the generation call fails."""
    def run(cmd, **kwargs):
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "1.0", "")
        return subprocess.CompletedProcess(cmd, 2, "", "boom")

    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"],
                          version_command=["mytool", "--version"])
    provider = AgenticCLIProvider(spec, runner=run)
    with pytest.raises(RuntimeError, match="boom"):
        provider.generate("x")


def test_timeout_is_reported_as_runtime_error():
    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"], timeout_seconds=1)
    # a timed-out probe still counts as available: the binary did start
    provider = AgenticCLIProvider(spec, runner=run)
    with pytest.raises(RuntimeError, match="timed out"):
        provider.generate("x")


def test_missing_binary_marks_provider_unavailable():
    def run(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    spec = AgenticCLISpec(name="ghost", command=["definitely-not-installed", "{prompt}"])
    provider = AgenticCLIProvider(spec, runner=run)
    assert provider.available is False
    with pytest.raises(HarnessUnavailable, match="ghost"):
        provider.generate("x")


def test_describe_records_provenance():
    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"],
                          version_command=["mytool", "--version"])
    provider = AgenticCLIProvider(spec, runner=_fake_runner("1.2.3"))
    info = provider.describe()
    assert info["name"] == "t"
    assert info["version"] == "1.2.3"
    assert "command" in info


def test_json_output_is_unwrapped_when_present():
    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"])
    provider = AgenticCLIProvider(spec, runner=_fake_runner('{"result": "the answer"}'))
    assert provider.generate("x") == "the answer"


def test_binary_that_exists_but_cannot_run_is_unavailable():
    """A broken install (e.g. node missing for a JS CLI) exits non-zero."""
    spec = AgenticCLISpec(name="broken", command=["mytool", "{prompt}"],
                          version_command=["mytool", "--version"])
    provider = AgenticCLIProvider(
        spec, runner=_fake_runner("", 127, "/usr/bin/env: 'node': No such file")
    )
    assert provider.available is False
    assert "127" in provider.unavailable_reason
    assert "node" in provider.unavailable_reason
    with pytest.raises(HarnessUnavailable, match="unavailable"):
        provider.generate("x")


def test_describe_reports_availability():
    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"],
                          version_command=["mytool", "--version"])
    info = AgenticCLIProvider(spec, runner=_fake_runner("1.2.3")).describe()
    assert info["available"] is True
    assert info["unavailable_reason"] is None
