"""How each agent harness is started, resumed and billed (spec §3.2).

Everything harness-specific lives in configs/simulation/harnesses.yaml so a
flag that changes between releases is fixed in config, not code.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

import yaml

_RATE_LIMIT = (r"rate[ _-]?limit|429 Too Many|usage limit|quota exceeded|"
               r"resource[ _-]exhausted|overloaded|"
               r"limit reached|hit your [\w-]* ?limit|resets? (at|in)|quota")

# Provider credentials. A child keeps only those its adapter lists in keep_env,
# so no harness can bill (or leak) another provider's key (Ruling R11).
SECRET_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
               "DEEPSEEK_API_KEY", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN",
               "HUGGING_FACE_HUB_TOKEN")


@dataclass(frozen=True)
class HarnessAdapter:
    name: str
    first: List[str]
    resume: Optional[List[str]] = None
    version: Optional[List[str]] = None
    session: str = "none"
    session_pattern: Optional[str] = None
    drop_env: List[str] = field(default_factory=list)
    keep_env: List[str] = field(default_factory=list)
    model: Optional[str] = None
    set_env: Dict[str, str] = field(default_factory=dict)
    rate_limit_pattern: str = _RATE_LIMIT
    timeout_seconds: int = 1800

    @staticmethod
    def _fill(template: List[str], prompt: str, session_id: Optional[str],
              workspace: Path) -> List[str]:
        out = []
        for token in template:
            if token == "{prompt}":
                out.append(prompt)
            else:
                out.append(token.replace("{session_id}", session_id or "")
                           .replace("{workspace}", str(workspace)))
        return out

    def first_command(self, prompt: str, session_id: Optional[str],
                      workspace: Path) -> List[str]:
        return self._fill(self.first, prompt, session_id, workspace)

    def resume_command(self, prompt: str, session_id: Optional[str],
                       workspace: Path) -> Optional[List[str]]:
        if not self.resume or not session_id:
            return None
        return self._fill(self.resume, prompt, session_id, workspace)

    def child_env(self, base: Mapping[str, str]) -> Dict[str, str]:
        dropped = set(self.drop_env) | (set(SECRET_VARS) - set(self.keep_env))
        env = {k: v for k, v in base.items() if k not in dropped}
        for key, value in self.set_env.items():
            env[key] = re.sub(r"\$\{(\w+)\}", lambda m: base.get(m.group(1), ""), value)
        return env

    def extract_session_id(self, stdout: str) -> Optional[str]:
        if not self.session_pattern:
            return None
        match = re.search(self.session_pattern, stdout or "")
        return match.group(1) if match else None

    def is_rate_limited(self, stdout: str, stderr: str) -> bool:
        pattern = re.compile(self.rate_limit_pattern, re.IGNORECASE)
        if pattern.search(stderr or ""):
            return True
        # Some harnesses report errors on stdout as a JSON event.
        return any(pattern.search(line) for line in (stdout or "").splitlines()
                   if '"error"' in line or '"is_error":true' in line.replace(" ", ""))


def load_adapters(path: str | Path) -> Dict[str, HarnessAdapter]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    adapters: Dict[str, HarnessAdapter] = {}
    for name, cfg in (raw.get("harnesses") or {}).items():
        if "{prompt}" not in (cfg.get("first") or []):
            raise ValueError(f"harness {name!r}: 'first' must contain '{{prompt}}'")
        adapters[name] = HarnessAdapter(
            name=name, first=list(cfg["first"]),
            resume=list(cfg["resume"]) if cfg.get("resume") else None,
            version=list(cfg["version"]) if cfg.get("version") else None,
            session=cfg.get("session", "none"),
            session_pattern=cfg.get("session_pattern"),
            drop_env=list(cfg.get("drop_env") or []),
            keep_env=list(cfg.get("keep_env") or []),
            model=cfg.get("model"),
            set_env=dict(cfg.get("set_env") or {}),
            rate_limit_pattern=cfg.get("rate_limit_pattern", _RATE_LIMIT),
            timeout_seconds=int(cfg.get("timeout_seconds", 1800)))
    return adapters


def probe_version(adapter: HarnessAdapter,
                  runner: Callable[..., subprocess.CompletedProcess] = subprocess.run
                  ) -> Optional[str]:
    if not adapter.version:
        return None
    try:
        result = runner(adapter.version, capture_output=True, text=True, timeout=60,
                        env=adapter.child_env(os.environ))
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return (result.stdout or "").strip() or None if result.returncode == 0 else None
