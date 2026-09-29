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
