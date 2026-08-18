"""History ablations for causal analysis of personalization (spec Table 4)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from ..common.schemas import Conversation, StepRecord
from .render import marker_message, render_step_pair

HISTORY_MODES = (
    "market_only", "onboarding_only", "recent_3", "recent_5",
    "full", "shuffled", "wrong_user", "contradictory",
)

CONTRADICTORY_K = 3


@dataclass
class HistoryContext:
    conversation: Conversation
    donors: Dict[str, Conversation] = field(default_factory=dict)
    utility_ranks_by_step: Dict[int, List[str]] = field(default_factory=dict)


def _onboarding_block(conv: Conversation) -> List[Dict[str, str]]:
    return [dict(turn) for turn in conv.onboarding] + [marker_message()]


def _completed_steps(conv: Conversation, step: int) -> List[StepRecord]:
    return [s for s in conv.steps if s.step < step]


def _pairs(steps: Sequence[StepRecord]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for record in steps:
        out.extend(render_step_pair(record))
    return out


def pick_wrong_user(user_id: str, donor_ids: Sequence[str], seed: int = 0) -> str:
    """Deterministic pairing: rotate the sorted id list by a non-zero offset.

    Constraining the offset to [1, n-1] makes returning the target impossible
    by construction, for any seed.
    """
    ordered = sorted(set(donor_ids) | {user_id})
    if len(ordered) < 2:
        raise ValueError("need at least 2 users to build a wrong-user condition")
    offset = 1 + (seed % (len(ordered) - 1))
    return ordered[(ordered.index(user_id) + offset) % len(ordered)]


def select_contradictory_steps(
    ctx: HistoryContext, step: int, k: int = CONTRADICTORY_K
) -> List[int]:
    """Completed steps whose realized choice sat lowest in the user's own
    utility ranking -- the user's most self-inconsistent decisions.

    Selection, not injection: every message stays a real recorded utterance,
    so the condition introduces no fabricated text (spec §5.8).
    """
    scored = []
    for record in _completed_steps(ctx.conversation, step):
        rank = ctx.utility_ranks_by_step.get(record.step, [])
        position = (
            rank.index(record.user_turn.choice)
            if record.user_turn.choice in rank
            else len(rank)
        )
        scored.append((-position, record.step))
    scored.sort()
    return sorted(s for _, s in scored[:k])


def build_history_messages(
    mode: str,
    ctx: HistoryContext,
    step: int,
    seed: int = 0,
) -> List[Dict[str, str]]:
    conv = ctx.conversation
    if mode not in HISTORY_MODES:
        raise ValueError(
            f"unknown history mode {mode!r}; expected one of {HISTORY_MODES}"
        )

    if mode == "market_only":
        return []
    if mode == "onboarding_only":
        return _onboarding_block(conv)

    head = _onboarding_block(conv)

    if mode == "full":
        return head + _pairs(_completed_steps(conv, step))

    if mode in {"recent_3", "recent_5"}:
        window = 3 if mode == "recent_3" else 5
        return head + _pairs(_completed_steps(conv, step)[-window:])

    if mode == "shuffled":
        steps = list(_completed_steps(conv, step))
        random.Random(seed).shuffle(steps)
        return head + _pairs(steps)

    if mode == "wrong_user":
        if not ctx.donors:
            raise ValueError(
                f"no donor conversation available for wrong_user ({conv.user_id})"
            )
        donor_id = pick_wrong_user(conv.user_id, list(ctx.donors), seed=seed)
        return head + _pairs(_completed_steps(ctx.donors[donor_id], step))

    # contradictory
    chosen = set(select_contradictory_steps(ctx, step))
    return head + _pairs(
        [s for s in _completed_steps(conv, step) if s.step in chosen]
    )
