"""Role-scoped evidence bundles.

The whitelist is enforced here in code, not in prompt wording, so a role
physically cannot receive data it is forbidden to see (spec §5.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..common.cache import content_hash
from ..common.schemas import PreferenceEstimate, SnapshotEntry
from ..common.tickers import company_name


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


def _candidate_names(ctx: GenerationContext) -> List[str]:
    """Company names only.

    A ticker -> name mapping would still put every symbol in front of the model
    as a dict key, and roles echo what they are shown.
    """
    return [company_name(t) for t in ctx.tape_tickers]


def _named_snapshot(snapshot: Dict[str, SnapshotEntry]) -> Dict[str, Any]:
    """Snapshot keyed by company name.

    Roles echo whatever surface form the evidence uses, so keying market
    features by ticker puts tickers into prose that is supposed to sound like
    people talking. Labels are built from the reference views, never from this
    payload, so renaming the keys here is presentation only.
    """
    return {company_name(t): e.model_dump() for t, e in snapshot.items()}


def _snapshots_up_to(ctx: GenerationContext, step: int) -> Dict[int, Dict[str, Any]]:
    return {
        s: _named_snapshot(snap)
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
            "candidates": _candidate_names(ctx),
            "snapshots": _snapshots_up_to(ctx, step),
        },
    )


def for_advisors(
    ctx: GenerationContext,
    step: int,
    top_picks: Optional[Dict[str, str]] = None,
) -> EvidenceBundle:
    """Advisors are the only role allowed to see the latent preference.

    `top_picks` is the asset at the head of each advisor's own reference
    ranking, by company name. Each advisor is the voice of one ranking, so
    letting it reason its own way to a favourite produced prose that argued for
    one asset while the ranking stored beside it began with another -- the
    utility advisor named its own top asset in under a quarter of steps.
    Ranking a ten-asset utility function by eye is not something to leave to
    the model when the answer is already computed.
    """
    _require_step(ctx, step)
    payload = {
            "step": step,
            "candidates": _candidate_names(ctx),
            "snapshot": _named_snapshot(ctx.snapshots_by_step[step]),
            "preference": ctx.preference.model_dump(),
            "history": list(ctx.step_history),
    }
    if top_picks:
        payload["your_pick"] = dict(top_picks)
    return EvidenceBundle(role="advisors", payload=payload)


def for_user_realizer(
    ctx: GenerationContext,
    step: int,
    mode: str,
    advisor_msgs: Optional[Dict[str, str]] = None,
) -> EvidenceBundle:
    """Evidence for the investor's turn.

    `advisor_msgs` is the advice this turn is answering. Without it the
    investor replies to advice they never saw, which is exactly what the
    rendered dialogue claims is happening. Only the prose is passed: the
    panel's `rank` fields are the reference views the benchmark scores
    against, so handing them to the user role would leak the labels into the
    dialogue that is supposed to be evidence for them.
    """
    _require_step(ctx, step)
    if mode not in {"realization", "simulation"}:
        raise EvidenceViolation(
            f"unknown mode {mode!r}; expected 'realization' or 'simulation'"
        )
    if advisor_msgs and any(not isinstance(v, str) for v in advisor_msgs.values()):
        raise EvidenceViolation(
            "advisor_msgs must carry prose only; ranks are labels, not dialogue"
        )

    payload: Dict[str, Any] = {
        "step": step,
        "user_id": ctx.user_id,
        "profile": ctx.profile,
        "onboarding": list(ctx.onboarding),
        "candidates": _candidate_names(ctx),
        "snapshot": _named_snapshot(ctx.snapshots_by_step[step]),
        "history": list(ctx.step_history),
        # Past choices as company names too: the model echoes whatever form it
        # is shown, so showing symbols here would put symbols in the prose.
        "past_choices": {s: company_name(a)
                         for s, a in ctx.observed_choices.items() if s < step},
    }
    if advisor_msgs:
        payload["advice_this_step"] = dict(advisor_msgs)
    if mode == "realization":
        if step not in ctx.observed_choices:
            raise EvidenceViolation(
                f"realization mode needs a recorded choice for step {step}"
            )
        payload["recorded_choice"] = company_name(ctx.observed_choices[step])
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
            "snapshot": _named_snapshot(ctx.snapshots_by_step[step]),
            "recorded_choice": (company_name(ctx.observed_choices[step])
                                if step in ctx.observed_choices else None),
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


def for_single_agent(
    ctx: GenerationContext,
    step: int,
    mode: str,
    top_picks: Dict[str, str],
    rankings: Dict[str, List[str]],
) -> EvidenceBundle:
    """One bundle for the arm that writes the whole turn in a single call.

    The panel and the investor are kept in separate sections rather than
    merged. Sharing one payload put `recorded_choice` in front of the
    advisors, who then wrote around it -- "given your choice, Tesla's higher
    volatility..." -- so the panel was reacting to a decision it is supposed to
    precede. That could not happen in the multi-agent arm, where each role gets
    its own whitelist, which made it an asymmetry between the arms rather than
    an effect of the architecture.
    """
    _require_step(ctx, step)
    panel = for_advisors(ctx, step, top_picks=top_picks).payload
    panel["rankings"] = {k: [company_name(t) for t in v] for k, v in rankings.items()}
    investor = for_user_realizer(ctx, step, mode).payload
    return EvidenceBundle(
        role="single_agent",
        payload={"panel_sees": panel, "investor_sees": investor},
    )
