"""Single-agent paired control arm (spec §5.3).

Consumes exactly the same evidence as the multi-agent arm but produces the
whole turn in one call, with no critic or coordinator stage.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from ..common.cache import ContentCache, content_hash
from ..common.references import ReferenceViews
from ..common.tickers import (
    advocated_asset, company_name, name_violation, resolve_asset,
    speak_company_names, spoken_symbols,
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
from .verify import AdviceVerifier, advisors_off_pick
from .pipeline_multi import (
    LLMBackend, _forbidden_terms, _ignores_the_panel,
    _panel_foreknows_choice, _repeats_an_earlier_turn, _unnamed_choice,
    openings_used,
)

def _top_picks(references: ReferenceViews) -> Dict[str, str]:
    """Each advisor's own ranking head, by company name."""
    return {
        "utility_advisor": company_name(references.utility_rank[0]),
        "momentum_advisor": company_name(references.momentum_rank[0]),
        "safety_advisor": company_name(references.safety_rank[0]),
    }


def _system_for(mode: str) -> str:
    """The brief for the arm that writes the whole turn in one call.

    Modelled on the author's original notebook prompt, which this arm is the
    controlled counterpart of: the three rankings are handed over rather than
    left to be derived, each advisor is told by name which asset to argue for,
    and the answer comes back as JSON so that no line can be mistaken for
    another. Deriving a ten-asset utility ranking by eye is not something to
    ask of a model when the answer is already computed -- doing so left the
    utility advisor arguing for its own top pick in 22% of steps.
    """
    return (
        "You simulate one step of a longitudinal financial advisory "
        "conversation: a three-advisor panel, then the investor's reply.\n\n"
        "PANEL. Each advisor sees only 'panel_sees' and speaks before the "
        "investor has said anything. Advisor 1 (Rational Utility) argues for "
        "the most balanced risk-adjusted choice; Advisor 2 (Market Momentum) "
        "for the strongest recent trend; Advisor 3 (Risk Sensitivity) for "
        "capital preservation and for that alone -- it weighs volatility and "
        "drawdown, never expected return and never how well an asset suits the "
        "investor's goals.\n"
        + roles.ADVISOR_PICK_RULE + "\n"
        "The panel does not know what the investor will choose. Never write "
        "'your choice', 'since you've chosen', or anything else that reacts to "
        "a decision that has not been spoken yet.\n\n"
        "INVESTOR. Speak in the first person as the client, about your own "
        "money -- never as an advisor, never addressing the reader as 'you'. "
        "Answer the advice you just heard: take one up, brush one aside, or "
        "say why none of it changes your mind.\n"
        + roles.decision_instruction(mode) + "\n\n"
        + roles._NO_LEAK +
        "Refer to every asset by COMPANY NAME, never by ticker symbol -- this "
        "is spoken advice, not a trading terminal.\n\n"
        'Return ONLY this JSON object: {"utility_advisor": "...", '
        '"momentum_advisor": "...", "safety_advisor": "...", "user": "..."}'
    )


class SingleAgentPipeline:
    def __init__(
        self,
        backend: LLMBackend,
        cache: Optional[ContentCache] = None,
        max_regenerations: int = 2,
        verifier_backend=None,
    ) -> None:
        self.backend = backend
        # Verification does not follow generation down to a cheaper model:
        # reading past a concession is exactly what a weaker reader misses.
        self.verifier_backend = verifier_backend or backend
        self.cache = cache
        self.max_regenerations = max_regenerations
        self._verifier: Optional[AdviceVerifier] = None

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

        bundle = ev.for_single_agent(
            ctx, step, mode,
            top_picks=_top_picks(references),
            rankings={
                "utility_advisor": references.utility_rank,
                "momentum_advisor": references.momentum_rank,
                "safety_advisor": references.safety_rank,
            },
        )

        violations: List[str] = []
        n_regen = 0
        rejection: List[str] = []
        while True:
            text = roles.strip_fences(self._call(
                _system_for(mode) + roles.retry_note(rejection)
                + (openings_used(ctx) if rejection else ""), bundle, provenance,
                salt=f"step{step}" if n_regen == 0 else f"step{step}#regen{n_regen}",
                use_cache=n_regen == 0,
            ))
            # JSON rather than prefixed lines: which speaker said what is then
            # a matter of reading a key, not of a regex agreeing with the model
            # about where one line ends.
            # A truncated or malformed answer is a fault of that attempt, not
            # of the batch: the run used to die on the one turn whose JSON came
            # back cut off, throwing away every participant after it.
            malformed = None
            turn = {}
            try:
                turn = json.loads(text)
            except json.JSONDecodeError as error:
                malformed = f"the answer was not valid JSON ({error})"
            if not malformed:
                missing = [k for k in ("utility_advisor", "momentum_advisor",
                                       "safety_advisor", "user")
                           if not turn.get(k)]
                if missing:
                    malformed = f"the answer is missing {missing}"
            if malformed:
                if n_regen >= self.max_regenerations:
                    raise ValueError(
                        f"single-agent output unusable after "
                        f"{n_regen} retries: {malformed}\n{text[:400]}")
                rejection = [malformed + "; return the whole object, complete "
                             "and closed, keeping each line short"]
                n_regen += 1
                continue
            panel_parsed = {k: {"msg": str(turn[k]).strip()}
                            for k in ("utility_advisor", "momentum_advisor",
                                      "safety_advisor")}
            user_msg = str(turn["user"]).strip()

            leaked = spoken_symbols(
                [user_msg] + [a["msg"] for a in panel_parsed.values()],
                ctx.tape_tickers)
            if self._verifier is None:
                self._verifier = AdviceVerifier(
                    self.verifier_backend, ctx.tape_tickers, cache=self.cache)
            off_pick = advisors_off_pick(
                panel_parsed, references, ctx.tape_tickers,
                self._verifier.recommended)
            unnamed = _unnamed_choice(ctx, step, mode, user_msg)
            repeated = _repeats_an_earlier_turn(ctx, user_msg)
            aloof = _ignores_the_panel(
                user_msg,
                {advocated_asset(a["msg"], ctx.tape_tickers)
                 for a in panel_parsed.values()},
                ctx.tape_tickers)
            foreknowledge = _panel_foreknows_choice(ctx, step, mode, panel_parsed)
            said = _forbidden_terms(
                [user_msg] + [a["msg"] for a in panel_parsed.values()])
            benchmark_words = (
                [f"the turn uses benchmark vocabulary a reader must never see: "
                 + ", ".join(said)] if said else [])
            faults = (list(off_pick) + foreknowledge + benchmark_words
                      + [f for f in (unnamed, repeated, aloof) if f]
                      + ([name_violation(leaked)] if leaked else []))
            if not faults or n_regen >= self.max_regenerations:
                break
            rejection = faults
            n_regen += 1

        violations.extend(off_pick)
        violations.extend(foreknowledge)
        violations.extend(benchmark_words)
        for fault in (unnamed, repeated, aloof):
            if fault:
                violations.append(fault)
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
