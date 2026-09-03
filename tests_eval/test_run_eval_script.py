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
    print("CFP_NEEDS_SERVER=0")
    print("CFP_KIND=openai")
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
