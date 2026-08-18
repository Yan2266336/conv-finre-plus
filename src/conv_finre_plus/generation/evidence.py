"""Role-scoped evidence bundles.

The whitelist is enforced here in code, not in prompt wording, so a role
physically cannot receive data it is forbidden to see (spec §5.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..common.cache import content_hash
from ..common.schemas import PreferenceEstimate, SnapshotEntry


class EvidenceViolation(Exception):
    """Raised when a caller asks for evidence a role must not receive."""


@dataclass
class GenerationContext:
    user_id: str
    user_name: str
    profile: Dict[str, Any]
    tape_tickers: List[str]
    snapshots_by_step: Dict[int, Dict[str, SnapshotEntry]]
    observed_choices: Dict[int, str]
    preference: PreferenceEstimate
    onboarding: List[Dict[str, str]] = field(default_factory=list)
    step_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceBundle:
    role: str
    payload: Dict[str, Any]

    @property
    def hash(self) -> str:
        return content_hash({"role": self.role, "payload": self.payload})


def _require_step(ctx: GenerationContext, step: int) -> None:
    if step not in ctx.snapshots_by_step:
        raise EvidenceViolation(f"step {step} not available in this context")


def _snapshots_up_to(ctx: GenerationContext, step: int) -> Dict[int, Dict[str, Any]]:
    return {
        s: {t: e.model_dump() for t, e in snap.items()}
        for s, snap in sorted(ctx.snapshots_by_step.items())
        if s <= step
    }


def for_profile_interpreter(ctx: GenerationContext) -> EvidenceBundle:
    return EvidenceBundle(
        role="profile_interpreter",
        payload={"user_id": ctx.user_id, "profile": ctx.profile},
    )


def for_market_narrator(ctx: GenerationContext, step: int) -> EvidenceBundle:
    _require_step(ctx, step)
    return EvidenceBundle(
        role="market_narrator",
        payload={
            "step": step,
            "candidates": list(ctx.tape_tickers),
            "snapshots": _snapshots_up_to(ctx, step),
        },
    )


def for_advisors(ctx: GenerationContext, step: int) -> EvidenceBundle:
    """Advisors are the only role allowed to see the latent preference."""
    _require_step(ctx, step)
    return EvidenceBundle(
        role="advisors",
        payload={
            "step": step,
            "candidates": list(ctx.tape_tickers),
            "snapshot": {t: e.model_dump()
                         for t, e in ctx.snapshots_by_step[step].items()},
            "preference": ctx.preference.model_dump(),
            "history": list(ctx.step_history),
        },
    )


def for_user_realizer(ctx: GenerationContext, step: int, mode: str) -> EvidenceBundle:
    _require_step(ctx, step)
    if mode not in {"realization", "simulation"}:
        raise EvidenceViolation(
            f"unknown mode {mode!r}; expected 'realization' or 'simulation'"
        )

    payload: Dict[str, Any] = {
        "step": step,
        "user_id": ctx.user_id,
        "profile": ctx.profile,
        "onboarding": list(ctx.onboarding),
        "candidates": list(ctx.tape_tickers),
        "snapshot": {t: e.model_dump()
                     for t, e in ctx.snapshots_by_step[step].items()},
        "history": list(ctx.step_history),
        "past_choices": {s: a for s, a in ctx.observed_choices.items() if s < step},
    }
    if mode == "realization":
        if step not in ctx.observed_choices:
            raise EvidenceViolation(
                f"realization mode needs a recorded choice for step {step}"
            )
        payload["recorded_choice"] = ctx.observed_choices[step]
    return EvidenceBundle(role="user_realizer", payload=payload)


def for_consistency_critic(
    ctx: GenerationContext, step: int, draft: Dict[str, Any]
) -> EvidenceBundle:
    _require_step(ctx, step)
    return EvidenceBundle(
        role="consistency_critic",
        payload={
            "step": step,
            "draft": draft,
            "profile": ctx.profile,
            "snapshot": {t: e.model_dump()
                         for t, e in ctx.snapshots_by_step[step].items()},
            "recorded_choice": ctx.observed_choices.get(step),
        },
    )


def for_coordinator(
    ctx: GenerationContext,
    step: int,
    draft: Dict[str, Any],
    critique: Dict[str, Any],
) -> EvidenceBundle:
    _require_step(ctx, step)
    return EvidenceBundle(
        role="coordinator",
        payload={"step": step, "draft": draft, "critique": critique},
    )
