"""Hard gate run before any condition is written to disk (spec §6.3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from ..generation.roles import FORBIDDEN_TERMS
from .conditions import Condition
from .render import ONBOARDING_MARKER

_PANEL_PREFIX = "Panel Discussion - "


@dataclass(frozen=True)
class LeakageViolation:
    record_id: str
    kind: str
    detail: str


def _post_onboarding_messages(
    messages: Sequence[Dict[str, str]]
) -> List[Dict[str, str]]:
    """Messages after the onboarding marker, excluding the final instruction."""
    marker_at = None
    for idx, message in enumerate(messages):
        if message.get("role") == "system" and ONBOARDING_MARKER in message.get(
            "content", ""
        ):
            marker_at = idx
            break
    body = messages[marker_at + 1:] if marker_at is not None else list(messages)
    return list(body[:-1]) if body else []


def check_record(record: Dict[str, Any], condition: Condition) -> List[LeakageViolation]:
    violations: List[LeakageViolation] = []
    record_id = str(record.get("id", "<unknown>"))
    messages: List[Dict[str, str]] = record.get("messages", [])
    meta: Dict[str, Any] = record.get("meta", {})
    labels: Dict[str, Any] = record.get("labels", {})

    # 1. forbidden terms anywhere in the conversation
    for message in messages:
        lowered = (message.get("content") or "").lower()
        for term in FORBIDDEN_TERMS:
            if term in lowered:
                violations.append(
                    LeakageViolation(
                        record_id, "forbidden_term",
                        f"message contains {term!r}: {lowered[:120]}",
                    )
                )

    body = _post_onboarding_messages(messages)

    # 2. history-free conditions must carry no completed step pairs
    if condition.history in {"market_only", "onboarding_only"}:
        panels = [m for m in body if (m.get("content") or "").startswith(_PANEL_PREFIX)]
        if panels:
            violations.append(
                LeakageViolation(
                    record_id, "empty_history",
                    f"{condition.history} carries {len(panels)} completed step(s)",
                )
            )
        if condition.history == "market_only" and any(
            m.get("role") != "user" for m in messages[:-1]
        ):
            violations.append(
                LeakageViolation(
                    record_id, "empty_history",
                    "market_only must contain only the step instruction",
                )
            )

    # 3. wrong_user history must come from somebody else.
    #    Comparing chosen tickers would be meaningless -- with 10 candidates two
    #    users coincide constantly -- so compare the actual utterances, which are
    #    effectively unique, plus the recorded donor id.
    if condition.history == "wrong_user":
        donor_id = meta.get("donor_user_id")
        if donor_id is None:
            violations.append(
                LeakageViolation(
                    record_id, "own_history_in_wrong_user",
                    "wrong_user record does not record which donor was used",
                )
            )
        elif donor_id == record.get("user_id"):
            violations.append(
                LeakageViolation(
                    record_id, "own_history_in_wrong_user",
                    f"donor is the target user itself ({donor_id})",
                )
            )
        own_turns = set(meta.get("own_turn_texts") or [])
        overlap = own_turns.intersection(
            (m.get("content") or "") for m in body if m.get("role") == "user"
        )
        if overlap:
            violations.append(
                LeakageViolation(
                    record_id, "own_history_in_wrong_user",
                    f"donor history replays {len(overlap)} of the target's own "
                    f"utterances, e.g. {sorted(overlap)[0][:80]!r}",
                )
            )

    # 4. no reference ranking may appear verbatim in the prompt
    prompt = str(record.get("prompt", ""))
    for key in ("utility_rank", "revealed_rank", "momentum_rank", "safety_rank"):
        ranking = labels.get(key) or []
        if len(ranking) >= 3 and ", ".join(ranking) in prompt:
            violations.append(
                LeakageViolation(
                    record_id, "label_in_prompt",
                    f"{key} appears verbatim in the prompt",
                )
            )

    # 5. Task A data must be built from recorded human actions only
    sources = set(meta.get("choice_sources") or [])
    if sources - {"human_ground_truth"}:
        violations.append(
            LeakageViolation(
                record_id, "choice_source_mismatch",
                f"Task A record carries choice sources {sorted(sources)}",
            )
        )

    return violations


def check_records(
    records: Sequence[Dict[str, Any]], condition: Condition
) -> List[LeakageViolation]:
    out: List[LeakageViolation] = []
    for record in records:
        out.extend(check_record(record, condition))
    return out
