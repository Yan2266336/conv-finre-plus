"""What scripts/run_eval.sh actually hands to the CLI.

A stub interpreter stands in for python, so these run the real script without a
model, a server or a GPU.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def stub(tmp_path):
    """An interpreter that records the arguments the script gives it."""
    capture = tmp_path / "argv.json"
    path = tmp_path / "stub.py"
    path.write_text(f'''#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
if "-c" in args:                      # the script's dependency check
    sys.exit(0)
if "--describe" in args:              # the registry lookup
    served = "qwen" in " ".join(args)
    print(f"CFP_NEEDS_SERVER={{int(served)}}")
    print("CFP_KIND=" + ("sglang_served" if served else "openai"))
    print("CFP_TP=2")
    print("CFP_CONTEXT_LENGTH=32768")
    print("CFP_MEM_FRACTION=0.85")
    print("CFP_EXTRA_ARGS=''")
    sys.exit(0)
open({str(capture)!r}, "w").write(json.dumps(args))
''', encoding="utf-8")
    path.chmod(0o755)
    return path, capture


def _run(stub_path, *args):
    env = dict(os.environ, CFP_PYTHON=f"{sys.executable}")
    env["CFP_PYTHON"] = str(stub_path)
    return subprocess.run(
        ["bash", "scripts/run_eval.sh", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )


def test_running_with_no_options_passes_no_empty_argument(stub):
    """A run with no options at all is the whole-benchmark case, and the one
    an empty-array expansion breaks: it becomes a single empty string, which
    argparse rejects as an unrecognized argument."""
    path, capture = stub
    result = _run(path, "gpt-4o")
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text(encoding="utf-8"))
    assert "" not in argv, f"an empty argument was passed: {argv}"
    assert argv[-2:] == ["--model", "gpt-4o"]


def test_options_are_passed_through(stub):
    path, capture = stub
    result = _run(path, "gpt-4o", "--limit", "5", "--no-resume")
    assert result.returncode == 0, result.stderr
    argv = json.loads(capture.read_text(encoding="utf-8"))
    assert "" not in argv
    assert "--limit" in argv and "5" in argv and "--no-resume" in argv


def test_upload_only_needs_no_gpu_for_a_local_model(stub, tmp_path):
    """Republishing a finished run must not require the hardware that produced
    it: the results are on disk, and a GPU adds nothing to sending them."""
    path, capture = stub
    result = _run(path, "qwen3.8-27b", "--upload-only",
                  "--hub-repo", "me/results")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "needs tp=" not in result.stderr
    argv = json.loads(capture.read_text(encoding="utf-8"))
    assert "--upload-only" in argv
    assert "--hub-repo" in argv and "me/results" in argv


def test_a_local_model_still_needs_a_gpu_when_it_is_actually_run(stub):
    path, _ = stub
    result = _run(path, "qwen3.8-27b")
    assert result.returncode != 0
    assert "needs tp=" in result.stderr or "no GPU here" in result.stderr


def test_output_actually_moves_where_results_go(tmp_path, monkeypatch):
    """`--output` exported CFP_OUTPUT_ROOT and nothing read it, so every run
    still wrote -- and uploaded -- under outputs/cfp_eval."""
    from cfp_eval.config import load_eval_config

    cfg_path = tmp_path / "m.yaml"
    cfg_path.write_text("run_name: t\noutput_root: outputs/cfp_eval\n", encoding="utf-8")
    monkeypatch.setenv("CFP_OUTPUT_ROOT", str(tmp_path / "elsewhere"))
    assert load_eval_config(cfg_path).output_root == str(tmp_path / "elsewhere")
    monkeypatch.delenv("CFP_OUTPUT_ROOT")
    assert load_eval_config(cfg_path).output_root == "outputs/cfp_eval"
