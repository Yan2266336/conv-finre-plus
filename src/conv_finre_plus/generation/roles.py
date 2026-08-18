"""Five functional roles of the multi-agent synthesis pipeline (spec §5.2)."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from .evidence import EvidenceBundle

ROLE_NAMES = (
    "profile_interpreter",
    "market_narrator",
    "advisors",
    "user_realizer",
    "consistency_critic",
    "coordinator",
)

# Terms that must never reach user-facing text. The generative roles are told
# to avoid them; the critic is given the same list so it can detect them.
FORBIDDEN_TERMS = (
    "utility function",
    "lambda",
    "gamma",
    "z-score",
    "inverse optimization",
    "utility rank",
    "momentum rank",
    "safety rank",
    "ground truth",
)

_NO_LEAK = (
    "Never mention any of these: " + ", ".join(FORBIDDEN_TERMS) + ". "
    "Never reveal any hidden benchmark label. "
)

# Roles that emit text a reader will see. The critic and coordinator only emit
# JSON verdicts, so they are held to a different contract.
GENERATIVE_ROLES = (
    "profile_interpreter",
    "market_narrator",
    "advisors",
    "user_realizer",
)

_SYSTEM_PROMPTS: Dict[str, str] = {
    "profile_interpreter": (
        "You convert structured questionnaire fields into bounded persona cues "
        "and constraints for a financial advisory simulation. "
        "Do not invent demographics, goals, or financial facts that are absent "
        "from the fields you are given. " + _NO_LEAK +
        "Return plain text only, at most 6 short sentences."
    ),
    "market_narrator": (
        "You turn observed market numbers into faithful natural language. "
        "You may only describe the figures you are given. Never use future "
        "prices, and never speculate about prices beyond the current step. "
        + _NO_LEAK +
        "Return plain text only, 2 to 4 sentences."
    ),
    "advisors": (
        "You simulate a panel of three financial advisors for one decision step. "
        "Advisor 1 (Rational Utility) argues for the most balanced risk-adjusted "
        "choice for this investor. Advisor 2 (Market Momentum) argues for the "
        "strongest recent trend. Advisor 3 (Risk Sensitivity) argues for capital "
        "preservation. " + _NO_LEAK +
        "Translate quantitative evidence into natural financial advice. "
        "Each advisor must name exactly one ticker in parentheses. "
        "Return exactly three lines, prefixed 'utility:', 'momentum:', 'risk:'. "
        "Plain text only, no JSON, no markdown fences."
    ),
    "user_realizer": (
        "You are the investor in a longitudinal advisory conversation. "
        "Your reasoning can be subjective, emotional, pragmatic, or inconsistent. "
        "You must stay consistent with your recorded behaviour and profile. "
        + _NO_LEAK +
        "Return plain text only, 1 to 2 sentences, naming the ticker you choose."
    ),
    "consistency_critic": (
        "You audit a draft advisory turn against its source evidence. "
        "Check factual grounding against the market snapshot, temporal order, "
        "role consistency, whether the recorded action was altered, and whether "
        "any hidden benchmark variable leaked. Do not introduce new content. "
        "Flag a leak if the draft mentions any of these: "
        + ", ".join(FORBIDDEN_TERMS) + ". "
        'Return a JSON object exactly like {"ok": true, "violations": []}. '
        "No markdown fences."
    ),
    "coordinator": (
        "You decide whether a drafted advisory turn is acceptable given the "
        "critic's findings. You must never override the gold structured evidence. "
        'Return a JSON object exactly like {"accept": true, "reason": "..."}. '
        "No markdown fences."
    ),
}

ONBOARDING_SYSTEM = (
    "Simulate a four-line onboarding interview between a financial advisor and "
    "a client, alternating 'advisor:' and 'user:'. Ground every client answer in "
    "the questionnaire fields you are given, and invent nothing else. "
    + _NO_LEAK +
    "Plain text only, exactly four lines, each prefixed 'advisor:' or 'user:'."
)


def system_prompt(role: str) -> str:
    if role not in _SYSTEM_PROMPTS:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLE_NAMES}")
    return _SYSTEM_PROMPTS[role]


def render_user_prompt(bundle: EvidenceBundle) -> str:
    return json.dumps(bundle.payload, indent=2, ensure_ascii=False, default=str)


def strip_fences(text: Optional[str]) -> str:
    if not text:
        return ""
    out = text.strip()
    out = re.sub(r"^```(?:json|text)?\s*", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*```$", "", out)
    return out.strip()


def extract_ticker(text: str, candidates: List[str]) -> Optional[str]:
    upper = strip_fences(text).upper()
    pattern = r"\b(" + "|".join(re.escape(c) for c in candidates) + r")\b"
    hits = re.findall(pattern, upper)
    return hits[-1] if hits else None


def parse_advisor_panel(text: str, candidates: List[str]) -> Dict[str, Dict[str, str]]:
    body = strip_fences(text)
    wanted = {
        "utility": "utility_advisor",
        "momentum": "momentum_advisor",
        "risk": "safety_advisor",
    }
    found: Dict[str, Dict[str, str]] = {}
    for line in body.splitlines():
        match = re.match(r"^\s*(utility|momentum|risk)\s*:\s*(.+)$", line, re.IGNORECASE)
        if match:
            key = wanted[match.group(1).lower()]
            found.setdefault(key, {"msg": match.group(2).strip()})
    missing = set(wanted.values()) - set(found)
    if missing:
        raise ValueError(
            f"missing advisor section(s): {sorted(missing)} in output:\n{body[:500]}"
        )
    return found


def parse_user_turn(text: str, candidates: List[str]) -> Dict[str, str]:
    body = strip_fences(text)
    if not body:
        raise ValueError("user turn was empty")
    return {"msg": body, "choice": extract_ticker(body, candidates) or ""}


def parse_critique(text: str) -> Dict[str, Any]:
    body = strip_fences(text)
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return {"ok": False, "violations": [f"critic output was not JSON: {body[:200]}"]}
    if not isinstance(obj, dict) or "ok" not in obj:
        return {"ok": False, "violations": [f"critic output missing 'ok': {body[:200]}"]}
    return {"ok": bool(obj["ok"]), "violations": list(obj.get("violations", []))}


def parse_coordinator(text: str) -> Dict[str, Any]:
    body = strip_fences(text)
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return {"accept": False,
                "reason": f"coordinator output was not JSON: {body[:200]}"}
    if not isinstance(obj, dict) or "accept" not in obj:
        return {"accept": False,
                "reason": f"coordinator output missing 'accept': {body[:200]}"}
    return {"accept": bool(obj["accept"]), "reason": str(obj.get("reason", ""))}


def parse_onboarding(text: str) -> List[Dict[str, str]]:
    body = strip_fences(text)
    turns: List[Dict[str, str]] = []
    role: Optional[str] = None
    buffer: List[str] = []

    def flush() -> None:
        if role and buffer:
            turns.append({"role": role, "content": " ".join(buffer).strip()})

    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = re.match(r"^(advisor|user)\s*:\s*(.*)$", line, re.IGNORECASE)
        if match:
            flush()
            role = match.group(1).lower()
            buffer = [match.group(2).strip()] if match.group(2).strip() else []
        elif role:
            buffer.append(line)
    flush()

    if not turns:
        raise ValueError(f"could not parse onboarding from:\n{body[:500]}")
    return turns
