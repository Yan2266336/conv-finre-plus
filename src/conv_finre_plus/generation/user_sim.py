"""Task B: agentic users choose freely, with no access to the human action."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from ..common.cache import ContentCache
from . import evidence as ev
from . import roles

_INSTRUCTION = (
    "You are simulating an individual retail investor making one weekly stock "
    "decision. Use only the profile, onboarding conversation, market snapshot, "
    "and your own past choices shown below. Decide which single stock to buy "
    "this step, as this person would decide -- not as an optimal agent would.\n"
    'Return a JSON object exactly like {"choice": "TICKER", "rationale": '
    '"one or two sentences", "confidence": 0.0} and nothing else.'
)

_LEAK_PATTERNS = (
    r"already\s+picked",
    r"already\s+chose",
    r"recorded[_\s]choice",
    r"this\s+step['’]?s\s+choice",
    r"actual\s+choice\s+at\s+this\s+step",
)


class SimulatorLeakage(Exception):
    """The prompt would have revealed the human action for the current step."""


def build_simulator_prompt(ev_ctx: ev.GenerationContext, step: int) -> str:
    bundle = ev.for_user_realizer(ev_ctx, step, mode="simulation")
    payload = dict(bundle.payload)
    payload.pop("preference", None)
    body = json.dumps(payload, indent=2, ensure_ascii=False, default=str)

    for pattern in _LEAK_PATTERNS:
        if re.search(pattern, body, re.IGNORECASE):
            raise SimulatorLeakage(
                f"simulator prompt for step {step} matched leakage pattern {pattern!r}"
            )
    return f"{_INSTRUCTION}\n\n{body}"


def parse_simulator_output(text: str, candidates: List[str]) -> Dict[str, Any]:
    body = roles.strip_fences(text)
    if not body:
        raise ValueError("simulator output was empty")

    choice: Optional[str] = None
    rationale = body
    confidence: Optional[float] = None

    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        obj = None

    if isinstance(obj, dict):
        choice = str(obj.get("choice", "")).strip().upper() or None
        rationale = str(obj.get("rationale", "")).strip() or body
        raw_conf = obj.get("confidence")
        confidence = float(raw_conf) if isinstance(raw_conf, (int, float)) else None
        if choice is not None and choice not in candidates:
            raise ValueError(
                f"simulator chose {choice!r}, which is not in the candidate set"
            )
    else:
        choice = roles.extract_ticker(body, candidates)

    if not choice:
        raise ValueError(f"could not read a candidate ticker from: {body[:200]}")
    return {"choice": choice, "rationale": rationale, "confidence": confidence}


class AgenticUserSimulator:
    def __init__(
        self,
        provider: Any,
        harness_name: str,
        run_idx: int = 0,
        cache: Optional[ContentCache] = None,
    ) -> None:
        self.provider = provider
        self.harness_name = harness_name
        self.run_idx = run_idx
        self.cache = cache

    def simulate_step(self, ctx: ev.GenerationContext, step: int) -> Dict[str, Any]:
        prompt = build_simulator_prompt(ctx, step)

        def compute() -> str:
            return self.provider.generate(prompt)

        if self.cache is None:
            text = compute()
        else:
            text = self.cache.get_or_compute(
                {
                    "harness": self.harness_name,
                    "run_idx": self.run_idx,
                    "user": ctx.user_id,
                    "step": step,
                    "prompt": prompt,
                },
                compute,
            )

        parsed = parse_simulator_output(text, ctx.tape_tickers)
        return {
            "step": step,
            "choice": parsed["choice"],
            "rationale": parsed["rationale"],
            "confidence": parsed["confidence"],
            "choice_source": "simulated",
            "harness": self.provider.describe(),
            "run_idx": self.run_idx,
        }
