"""Subprocess providers for system-level agentic harnesses (spec §5.4)."""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

Runner = Callable[..., subprocess.CompletedProcess]


class HarnessUnavailable(Exception):
    """The harness binary is not installed on this machine."""


@dataclass(frozen=True)
class AgenticCLISpec:
    name: str
    command: List[str]
    version_command: Optional[List[str]] = None
    timeout_seconds: int = 300
    env: Dict[str, str] = field(default_factory=dict)


HARNESS_SPECS: Dict[str, AgenticCLISpec] = {
    "claude_code": AgenticCLISpec(
        name="claude_code",
        command=["claude", "-p", "{prompt}", "--output-format", "json"],
        version_command=["claude", "--version"],
    ),
    "codex": AgenticCLISpec(
        name="codex",
        command=["codex", "exec", "{prompt}"],
        version_command=["codex", "--version"],
    ),
    "openclaw": AgenticCLISpec(
        name="openclaw",
        command=["openclaw", "run", "{prompt}"],
        version_command=["openclaw", "--version"],
    ),
    # PLACEHOLDER: the real invocation is unknown until the tool is installed.
    # Override it in YAML rather than editing this file -- see load_harness_specs.
    "deepseek_harness": AgenticCLISpec(
        name="deepseek_harness",
        command=["deepseek-harness", "run", "{prompt}"],
        version_command=["deepseek-harness", "--version"],
    ),
}

# Presets whose command line has not yet been confirmed against a real install.
UNVERIFIED_PRESETS = frozenset({"openclaw", "deepseek_harness"})


def load_harness_specs(
    overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, AgenticCLISpec]:
    """Merge YAML-declared harness definitions over the built-in presets.

    Lets a newly installed harness be wired up in config alone:

        harnesses:
          deepseek_harness:
            command: ["deepseek", "chat", "--prompt", "{prompt}"]
            version_command: ["deepseek", "--version"]
            timeout_seconds: 600
    """
    specs = dict(HARNESS_SPECS)
    for name, cfg in (overrides or {}).items():
        base = specs.get(name)
        command = list(cfg.get("command") or (base.command if base else []))
        if not command:
            raise ValueError(f"harness {name!r} needs a 'command'")
        if "{prompt}" not in command:
            raise ValueError(
                f"harness {name!r} command must contain the '{{prompt}}' placeholder"
            )
        version_command = cfg.get("version_command")
        specs[name] = AgenticCLISpec(
            name=name,
            command=command,
            version_command=(
                list(version_command) if version_command is not None
                else (base.version_command if base else None)
            ),
            timeout_seconds=int(
                cfg.get("timeout_seconds", base.timeout_seconds if base else 300)
            ),
            env=dict(cfg.get("env", base.env if base else {})),
        )
    return specs


def _unwrap(stdout: str) -> str:
    """Harnesses that emit JSON wrap the answer; plain-text ones do not."""
    text = stdout.strip()
    if not text.startswith("{"):
        return text
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return text
    for key in ("result", "response", "output", "text", "content"):
        if isinstance(obj.get(key), str):
            return obj[key]
    return text


class AgenticCLIProvider:
    def __init__(self, spec: AgenticCLISpec, runner: Optional[Runner] = None) -> None:
        self.spec = spec
        self._runner: Runner = runner or subprocess.run
        self._available: Optional[bool] = None
        self._version: Optional[str] = None
        self._unavailable_reason: Optional[str] = None

    def _run(self, cmd: List[str]) -> subprocess.CompletedProcess:
        env = {**os.environ, **self.spec.env}
        return self._runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.spec.timeout_seconds,
            env=env,
        )

    @property
    def available(self) -> bool:
        """Probe the harness once.

        A binary that exists but cannot run (missing interpreter, broken
        install) exits non-zero with no output. Treating that as available
        would defer the failure to the middle of a long generation run, so
        the probe requires a clean exit.
        """
        if self._available is None:
            probe = [p for p in (self.spec.version_command or self.spec.command)
                     if p != "{prompt}"]
            try:
                result = self._run(probe)
            except FileNotFoundError:
                self._available = False
                self._unavailable_reason = f"binary {self.spec.command[0]!r} not found"
            except subprocess.TimeoutExpired:
                self._available = True
            else:
                if result.returncode != 0:
                    self._available = False
                    detail = (result.stderr or result.stdout or "").strip()
                    self._unavailable_reason = (
                        f"probe exited {result.returncode}: {detail[:200]}"
                    )
                else:
                    self._available = True
                    self._version = (result.stdout or "").strip() or None
        return bool(self._available)

    @property
    def unavailable_reason(self) -> Optional[str]:
        self.available
        return self._unavailable_reason

    @property
    def version(self) -> Optional[str]:
        self.available  # populates _version as a side effect
        return self._version

    def generate(self, prompt: str) -> str:
        if not self.available:
            raise HarnessUnavailable(
                f"harness {self.spec.name!r} is unavailable: {self._unavailable_reason}"
            )
        cmd = [prompt if part == "{prompt}" else part for part in self.spec.command]
        try:
            result = self._run(cmd)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"harness {self.spec.name!r} timed out after "
                f"{self.spec.timeout_seconds}s"
            ) from exc
        except FileNotFoundError as exc:
            raise HarnessUnavailable(
                f"harness {self.spec.name!r} is not installed"
            ) from exc

        if result.returncode != 0:
            raise RuntimeError(
                f"harness {self.spec.name!r} exited {result.returncode}: "
                f"{(result.stderr or '').strip()}"
            )
        return _unwrap(result.stdout or "")

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.spec.name,
            "version": self.version,
            "available": self.available,
            "unavailable_reason": self._unavailable_reason,
            "command": list(self.spec.command),
            "timeout_seconds": self.spec.timeout_seconds,
        }
