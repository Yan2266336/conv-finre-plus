import subprocess
from pathlib import Path

from conv_finre_plus.simulation.harness import HarnessAdapter, load_adapters, probe_version

CONFIG = Path("configs/simulation/harnesses.yaml")


def test_config_has_the_four_harnesses():
    adapters = load_adapters(CONFIG)
    assert set(adapters) == {"claude_code", "codex", "deepseek_harness", "openclaw"}
    assert "ANTHROPIC_API_KEY" in adapters["claude_code"].drop_env
    assert "OPENAI_API_KEY" in adapters["codex"].drop_env


def test_command_filling_keeps_prompt_whole():
    a = HarnessAdapter(name="x", first=["x", "-p", "{prompt}", "--id", "{session_id}", "-C", "{workspace}"],
                       resume=["x", "--resume", "{session_id}", "{prompt}"])
    prompt = "Read TASK.md {braces} and go"
    cmd = a.first_command(prompt, "abc", Path("/w"))
    assert cmd == ["x", "-p", prompt, "--id", "abc", "-C", "/w"]
    assert a.resume_command("go", None, Path("/w")) is None
    assert a.resume_command("go", "abc", Path("/w")) == ["x", "--resume", "abc", "go"]
    assert HarnessAdapter(name="y", first=["y", "{prompt}"]).resume_command("go", "s", Path("/w")) is None


def test_child_env_drops_keys_and_expands():
    a = HarnessAdapter(name="x", first=["x", "{prompt}"], drop_env=["ANTHROPIC_API_KEY"],
                       set_env={"GEMINI_API_KEY": "${MY_GEMINI}"})
    env = a.child_env({"ANTHROPIC_API_KEY": "k", "PATH": "/bin", "MY_GEMINI": "g"})
    assert "ANTHROPIC_API_KEY" not in env and env["PATH"] == "/bin" and env["GEMINI_API_KEY"] == "g"


def test_session_id_parse_and_rate_limit():
    a = HarnessAdapter(name="codex", first=["c", "{prompt}"], session="parse",
                       session_pattern=r'"thread_id"\s*:\s*"([0-9a-f-]{36})"')
    out = '{"type":"thread.started","thread_id":"0199a213-81c0-7800-8aa1-bbab2a035a53"}'
    assert a.extract_session_id(out) == "0199a213-81c0-7800-8aa1-bbab2a035a53"
    assert a.extract_session_id("nothing") is None
    assert a.is_rate_limited("", "Error: usage limit reached, try again later")
    assert a.is_rate_limited("", "HTTP 429 Too Many Requests")
    assert not a.is_rate_limited("the stock hit a limit", "")


def test_probe_version():
    def runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="9.9.9\n", stderr="")
    a = HarnessAdapter(name="x", first=["x", "{prompt}"], version=["x", "--version"])
    assert probe_version(a, runner) == "9.9.9"
    assert probe_version(HarnessAdapter(name="x", first=["x", "{prompt}"]), runner) is None


def test_child_env_keeps_only_own_secret():
    """F3 / Ruling R11: no harness sees another provider's key."""
    from conv_finre_plus.simulation.harness import SECRET_VARS

    base = {k: f"value-of-{k}" for k in SECRET_VARS}
    base["PATH"] = "/bin"
    own = {"claude_code": set(), "codex": set(), "deepseek_harness": {"DEEPSEEK_API_KEY"},
           "openclaw": {"GEMINI_API_KEY"}}
    for name, a in load_adapters(CONFIG).items():
        env = a.child_env(base)
        assert {k for k in SECRET_VARS if k in env} == own[name], name
        assert env["PATH"] == "/bin"


def test_yaml_pins_and_codex_resume_sandbox():
    """F4/F5: codex resume is sandboxed like first; claude never self-updates;
    every adapter carries a model slot."""
    adapters = load_adapters(CONFIG)
    first, resume = adapters["codex"].first, adapters["codex"].resume
    i, j = first.index("--sandbox"), resume.index("--sandbox")
    assert first[i + 1] == resume[j + 1] == "read-only"
    assert first[i - 2:i] == resume[j - 2:j] == ["-C", "{workspace}"]
    assert adapters["claude_code"].set_env.get("DISABLE_AUTOUPDATER") == "1"
    assert all(hasattr(a, "model") for a in adapters.values())
    a = HarnessAdapter(name="x", first=["x", "{prompt}"], model="m-1")
    assert a.model == "m-1" and HarnessAdapter(name="y", first=["y", "{prompt}"]).model is None


def test_rate_limit_pattern_covers_subscription_messages():
    """F6: the wording subscription CLIs use when a plan's allowance runs out."""
    a = HarnessAdapter(name="x", first=["x", "{prompt}"])
    for msg in ("Claude AI usage limit reached|1759000000", "5-hour limit reached",
                "You've hit your usage limit. Upgrade or try again", "hit your limit",
                "Your limit resets at 3pm", "resets in 2 hours", "You exceeded your quota"):
        assert a.is_rate_limited("", msg), msg
