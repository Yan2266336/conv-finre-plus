"""Rendering canonical records into the published message format.

Formats here are load-bearing: they must reproduce
`evaluation/conv_finre_eval_10users.jsonl` byte for byte so that new datasets
stay comparable with already-published results.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..common.schemas import SnapshotEntry, StepRecord

ONBOARDING_MARKER = "The onboarding is complete. A panel of experts has joined."

_SNAPSHOT_FIELD_ORDER = (
    "7d_ret", "vol", "mdd", "mu", "var", "current_price", "price_trend",
)


def marker_message() -> Dict[str, str]:
    return {"role": "system", "content": ONBOARDING_MARKER}


def render_panel_message(step: StepRecord) -> str:
    panel = step.advisor_panel
    return (
        "Panel Discussion - "
        f"Advisor1: {panel.utility_advisor.msg} "
        f"Advisor2: {panel.momentum_advisor.msg} "
        f"Advisor3: {panel.safety_advisor.msg}"
    )


def render_step_pair(step: StepRecord) -> List[Dict[str, str]]:
    return [
        {"role": "advisor", "content": render_panel_message(step)},
        {"role": "user", "content": step.user_turn.msg},
    ]


def _fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _entry_fields(entry: SnapshotEntry) -> Dict[str, str]:
    return {
        "7d_ret": f"{entry.ret_7d:.2%}",
        "vol": f"{entry.vol:.4f}",
        "mdd": _fmt(entry.mdd),
        "mu": _fmt(entry.mu),
        "var": _fmt(entry.var),
        "current_price": f"${entry.current_price:.2f}",
        "price_trend": str([f"${p:.2f}" for p in entry.price_trend]),
    }


def format_market_snapshot(
    snapshot: Dict[str, SnapshotEntry], tickers: List[str]
) -> str:
    lines: List[str] = []
    for ticker in tickers:
        fields = _entry_fields(snapshot[ticker])
        parts = [f"{k}={fields[k]}" for k in _SNAPSHOT_FIELD_ORDER]
        lines.append(f"{ticker}: " + ", ".join(parts))
    return "\n".join(lines)


def messages_to_prompt_text(messages: List[Dict[str, str]]) -> str:
    chunks = []
    for message in messages:
        role = (message.get("role") or "").upper()
        content = (message.get("content") or "").strip()
        chunks.append(f"[{role}]\n{content}")
    return "\n\n".join(chunks)
