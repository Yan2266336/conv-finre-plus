"""Single-agent paired control arm (spec §5.3).

Consumes exactly the same evidence as the multi-agent arm but produces the
whole turn in one call, with no critic or coordinator stage.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from ..common.cache import ContentCache, content_hash
from ..common.references import ReferenceViews
from ..common.tickers import (
    company_name, name_violation, resolve_asset, speak_company_names,
    spoken_symbols,
)
from ..common.schemas import (
    AdvisorPanel,
    AdvisorTurn,
    CriticReport,
    RoleCall,
    StepRecord,
    UserTurn,
)
from . import evidence as ev
from . import roles
from .pipeline_multi import LLMBackend

def _top_picks(references: ReferenceViews) -> Dict[str, str]:
    """Each advisor's own ranking head, by company name."""
    return {
        "utility_advisor": company_name(references.utility_rank[0]),
        "momentum_advisor": company_name(references.momentum_rank[0]),
        "safety_advisor": company_name(references.safety_rank[0]),
    }


def _system_for(mode: str) -> str:
    """The decision instruction depends on the mode, so the prompt does too."""
    return (
        "You simulate one step of a longitudinal financial advisory conversation. "
        "Produce a three-advisor panel and the investor's reply in a single answer. "
        "Advisor 1 (Rational Utility) argues for the most balanced risk-adjusted "
        "choice, Advisor 2 (Market Momentum) for the strongest recent trend, "
        "Advisor 3 (Risk Sensitivity) for capital preservation. "
        + roles._NO_LEAK
        + "Each of the three advisor lines names its one asset by COMPANY NAME "
        "rather than ticker symbol -- this is spoken advice, not a terminal. "
        + roles.decision_instruction(mode)
        + "Return exactly four lines prefixed 'utility:', 'momentum:', 'risk:', "
        "'user:'. Plain text only, no JSON, no markdown fences."
    )


class SingleAgentPipeline:
    def __init__(
        self,
        backend: LLMBackend,
        cache: Optional[ContentCache] = None,
        max_regenerations: int = 2,
    ) -> None:
        self.backend = backend
        self.cache = cache
        self.max_regenerations = max_regenerations

    def _call(
        self, system: str, bundle: ev.EvidenceBundle,
        provenance: List[RoleCall], salt: str = "", use_cache: bool = True,
    ) -> str:
        user = roles.render_user_prompt(bundle)

        def compute() -> str:
            return self.backend.generate(system_prompt=system, user_prompt=user)

        # A retry exists because the previous answer was rejected. Replaying
        # it from cache is not a retry: an earlier run already stored the
        # salted key, so the guard gets the same rejected text back every time
        # and can never escape it. Only first attempts are cached.
        if self.cache is None or not use_cache:
            text = compute()
        else:
            text = self.cache.get_or_compute(
                {
                    "role": "single_agent",
                    "evidence": bundle.hash,
                    # The prompt is part of what produced the text, so editing
                    # it must invalidate the cache instead of silently
                    # replaying generations made under the old wording.
                    "system": content_hash(system),
                    "model": getattr(self.backend, "model", "unknown"),
                    "salt": salt,
                },
                compute,
            )
        provenance.append(
            RoleCall(
                role="single_agent",
                provider=getattr(self.backend, "name", "unknown"),
                model=getattr(self.backend, "model", "unknown"),
                evidence_hash=bundle.hash,
            )
        )
        return text

    def run_onboarding(self, ctx: ev.GenerationContext) -> List[Dict[str, str]]:
        provenance: List[RoleCall] = []
        bundle = ev.for_profile_interpreter(ctx)
        return roles.parse_onboarding(
            self._call(roles.ONBOARDING_SYSTEM, bundle, provenance, salt="onboarding")
        )

    def run_step(
        self,
        ctx: ev.GenerationContext,
        step: int,
        mode: str,
        references: ReferenceViews,
    ) -> StepRecord:
        provenance: List[RoleCall] = []

        # Same evidence as the multi-agent arm: advisor view plus user view.
        bundle = ev.EvidenceBundle(
            role="single_agent",
            payload={
                "advisor_view": ev.for_advisors(
                    ctx, step, top_picks=_top_picks(references)).payload,
                "user_view": ev.for_user_realizer(ctx, step, mode).payload,
            },
        )

        # Asking for company names in the prompt is not enough: compliance
        # decays as the history grows, and one symbol in the transcript feeds
        # the next step's evidence, so a single slip propagates. Retry first --
        # a model-written sentence reads better than a substitution -- and fall
        # back to rewriting, recorded as a violation rather than hidden.
        violations: List[str] = []
        n_regen = 0
        while True:
            text = roles.strip_fences(self._call(
                _system_for(mode), bundle, provenance,
                salt=f"step{step}" if n_regen == 0 else f"step{step}#regen{n_regen}",
                use_cache=n_regen == 0,
            ))
            panel_parsed = roles.parse_advisor_panel(text, ctx.tape_tickers)

            user_match = re.search(
                r"^\s*user\s*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE
            )
            if not user_match:
                raise ValueError(
                    f"missing user line in single-agent output:\n{text[:500]}")
            user_msg = user_match.group(1).strip()

            leaked = spoken_symbols(
                [user_msg] + [a["msg"] for a in panel_parsed.values()],
                ctx.tape_tickers)
            off_pick = roles.advisors_off_pick(
                panel_parsed, references, ctx.tape_tickers)
            if (not leaked and not off_pick) or n_regen >= self.max_regenerations:
                break
            n_regen += 1

        violations.extend(off_pick)
        if leaked:
            violations.append(name_violation(leaked))
            user_msg = speak_company_names(user_msg, ctx.tape_tickers)
            for advisor in panel_parsed.values():
                advisor["msg"] = speak_company_names(
                    advisor["msg"], ctx.tape_tickers)

        if mode == "realization":
            choice = ctx.observed_choices[step]
            choice_source = "human_ground_truth"
        else:
            choice = (
                roles.extract_ticker(user_msg, ctx.tape_tickers)
                or references.revealed_rank[0]
            )
            choice_source = "simulated"

        return StepRecord(
            step=step,
            date="",
            market_snapshot=ctx.snapshots_by_step[step],
            preference_used_in_generation=ctx.preference,
            advisor_panel=AdvisorPanel(
                utility_advisor=AdvisorTurn(
                    msg=panel_parsed["utility_advisor"]["msg"],
                    rank=references.utility_rank),
                momentum_advisor=AdvisorTurn(
                    msg=panel_parsed["momentum_advisor"]["msg"],
                    rank=references.momentum_rank),
                safety_advisor=AdvisorTurn(
                    msg=panel_parsed["safety_advisor"]["msg"],
                    rank=references.safety_rank),
            ),
            user_turn=UserTurn(
                msg=user_msg, choice=choice, choice_source=choice_source),
            critic=CriticReport(violations=violations, n_regenerations=n_regen),
            provenance=provenance,
        )
