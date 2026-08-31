"""Multi-agent conversation synthesis (spec §5.2)."""
from __future__ import annotations

import re

from typing import Dict, List, Optional, Protocol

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


class LLMBackend(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class ScriptedBackend:
    """Deterministic backend for tests: replays canned responses per role."""

    name = "scripted"
    model = "scripted"

    def __init__(self, responses: Dict[str, List[str]]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}
        self._cursor: Dict[str, int] = {k: 0 for k in responses}

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        role = next(iter(self._responses))
        queue = self._responses[role]
        idx = min(self._cursor[role], len(queue) - 1)
        self._cursor[role] += 1
        return queue[idx]


def _unnamed_choice(ctx, step: int, mode: str, msg: str):
    """The turn commits to the recorded asset without ever naming it.

    "I've seen this bank hold steady through every swing" settles on JPMorgan
    Chase and reads perfectly, but nothing downstream can tell -- the dataset
    is scored by which asset the turn names, and a description is not a name.
    """
    if mode != "realization":
        return None
    from ..common.tickers import company_name, find_assets

    recorded = ctx.observed_choices.get(step)
    if recorded is None or recorded in find_assets(msg, ctx.tape_tickers):
        return None
    return (f"the turn never names {company_name(recorded)}, the asset it "
            "commits to; refer to it by company name")


# The panel speaks before the investor does. In the single-agent arm the whole
# turn comes from one call, so the recorded choice sits in the same payload,
# and the advisors wrote around it: "given your choice, Tesla's higher
# volatility...". The multi-agent arm cannot do this -- its advisors never see
# the choice -- so left alone it would read as an effect of the architecture.
_FOREKNOWLEDGE = re.compile(
    r"\b(you'?ve chosen|you have chosen|you chose|your choice|you'?re set on|"
    r"you are set on|you'?ve picked|you'?ve gone with|you'?re going with|"
    r"you'?ve settled|since you|your pick|you'?ve decided)\b", re.IGNORECASE)


def _panel_foreknows_choice(ctx, step: int, mode: str, parsed) -> List[str]:
    """Advisor lines that react to the choice the investor has not yet made."""
    if mode != "realization":
        return []
    from ..common.tickers import company_name, find_assets

    recorded = ctx.observed_choices.get(step)
    if recorded is None:
        return []
    out = []
    for role, advisor in parsed.items():
        msg = advisor["msg"]
        if _FOREKNOWLEDGE.search(msg) and recorded in find_assets(
            msg, ctx.tape_tickers
        ):
            out.append(
                f"{role} refers to the investor's choice of "
                f"{company_name(recorded)}, which has not been spoken yet"
            )
    return out


def _overlap(a: str, b: str) -> float:
    left, right = set(a.lower().split()), set(b.lower().split())
    return len(left & right) / len(left | right) if left | right else 0.0


def _repeats_an_earlier_turn(ctx, msg: str):
    """The investor has said this before, in the same words.

    Realization mode holds the choice fixed for runs of steps at a time, and
    the evidence barely moves with it, so a model handed the same input twice
    writes the same sentence twice -- 40% of one arm's turns repeated an
    earlier one, a fifth of them word for word. Asking for variety in the
    prompt does not hold, because nothing in the second prompt differs from
    the first.
    """
    said = [h.get("user_message", "") for h in ctx.step_history]
    for earlier in said:
        if msg.strip() == earlier.strip():
            return ("this repeats an earlier turn word for word: "
                    f"{earlier[:70]!r}")
        if _overlap(msg, earlier) >= 0.8:
            return ("this says the same thing as an earlier turn in nearly the "
                    f"same words: {earlier[:70]!r}")
    return None


def openings_used(ctx) -> str:
    """The turn openings already spent, so a retry can avoid them."""
    seen = []
    for h in ctx.step_history:
        opening = " ".join(str(h.get("user_message", "")).split()[:4])
        if opening and opening not in seen:
            seen.append(opening)
    if not seen:
        return ""
    return (" Openings already used, none of which may be reused: "
            + "; ".join(f"'{o}'" for o in seen[-8:]) + ".")


def _ignores_the_panel(msg: str, panel_picks, candidates) -> Optional[str]:
    """The reply engages with nothing the panel said.

    The rendered dialogue is three pieces of advice followed by a reply, so a
    turn that only explains its own reasoning is not answering anyone. Measured
    against a shuffled null model, one model's turns overlapped their own
    step's advice no more often than they overlapped a random step's.

    A turn that keeps the asset an advisor argued for has engaged with it; one
    that goes elsewhere has to name at least one of the picks it passed over.
    """
    from ..common.tickers import company_name, find_assets

    picks = {p for p in panel_picks if p}
    if not picks:
        return None
    mentioned = set(find_assets(msg, candidates))
    if mentioned & picks:
        return None
    return ("the turn answers none of the advice: name at least one of "
            + ", ".join(sorted(company_name(p) for p in picks))
            + " and say what you are doing with that recommendation")


def _forbidden_terms(texts) -> List[str]:
    """Benchmark vocabulary that reached user-facing prose.

    Generation used to leave this to the prompt and the critic while the
    dataset stage enforced it deterministically, so a turn could pass here and
    be rejected there -- "keeping it at the top of my safety ranking" contains
    the name of a reference view, which tells the reader a ranking exists and
    what heads it. The two stages now apply the same rule, matched as substrings
    exactly as the dataset stage does: "safety ranking" contains "safety rank".
    """
    from .roles import FORBIDDEN_TERMS

    found = []
    for text in texts:
        lowered = (text or "").lower()
        for term in FORBIDDEN_TERMS:
            if term in lowered and term not in found:
                found.append(term)
    return found


class MultiAgentPipeline:
    def __init__(
        self,
        backends: Dict[str, LLMBackend],
        max_regenerations: int = 2,
        cache: Optional[ContentCache] = None,
    ) -> None:
        missing = set(roles.ROLE_NAMES) - set(backends)
        if missing:
            raise ValueError(f"missing backends for roles: {sorted(missing)}")
        self.backends = backends
        self.max_regenerations = max_regenerations
        self._verifier: Optional[AdviceVerifier] = None
        self.cache = cache

    def _call(
        self,
        role: str,
        bundle: ev.EvidenceBundle,
        provenance: List[RoleCall],
        salt: str = "",
        use_cache: bool = True,
        system_override: Optional[str] = None,
    ) -> str:
        backend = self.backends[role]
        system = system_override or roles.system_prompt(role)
        user = roles.render_user_prompt(bundle)

        def compute() -> str:
            return backend.generate(system_prompt=system, user_prompt=user)

        # A retry exists because the previous answer was rejected. Replaying
        # it from cache is not a retry: an earlier run already stored the
        # salted key, so the guard gets the same rejected text back every time
        # and can never escape it. Only first attempts are cached.
        if self.cache is None or not use_cache:
            text = compute()
        else:
            text = self.cache.get_or_compute(
                {
                    "role": role,
                    "evidence": bundle.hash,
                    # The prompt is part of what produced the text, so editing
                    # it must invalidate the cache instead of silently
                    # replaying generations made under the old wording.
                    "system": content_hash(system),
                    "model": getattr(backend, "model", "unknown"),
                    "salt": salt,
                },
                compute,
            )

        provenance.append(
            RoleCall(
                role=role,
                provider=getattr(backend, "name", "unknown"),
                model=getattr(backend, "model", "unknown"),
                evidence_hash=bundle.hash,
            )
        )
        return text

    def run_onboarding(self, ctx: ev.GenerationContext) -> List[Dict[str, str]]:
        provenance: List[RoleCall] = []
        bundle = ev.for_profile_interpreter(ctx)
        self._call("profile_interpreter", bundle, provenance)
        text = self._call(
            "user_realizer", bundle, provenance,
            salt="onboarding", system_override=roles.ONBOARDING_SYSTEM,
        )
        return roles.parse_onboarding(text)

    def run_step(
        self,
        ctx: ev.GenerationContext,
        step: int,
        mode: str,
        references: ReferenceViews,
    ) -> StepRecord:
        provenance: List[RoleCall] = []

        self._call("market_narrator", ev.for_market_narrator(ctx, step), provenance)

        top_picks = {
            "utility_advisor": company_name(references.utility_rank[0]),
            "momentum_advisor": company_name(references.momentum_rank[0]),
            "safety_advisor": company_name(references.safety_rank[0]),
        }
        advisor_bundle = ev.for_advisors(ctx, step, top_picks=top_picks)
        violations: List[str] = []

        # Company names are enforced in code, not left to the prompt: the
        # instruction loses salience as the history grows, and one symbol in
        # the transcript feeds the next step's evidence. Retry first, since a
        # sentence the model wrote reads better than a substitution.
        rejection: List[str] = []
        for attempt in range(self.max_regenerations + 1):
            parsed = roles.parse_advisor_panel(
                self._call("advisors", advisor_bundle, provenance,
                           salt="" if attempt == 0 else f"step{step}#names{attempt}",
                           use_cache=attempt == 0,
                           system_override=roles.system_prompt("advisors")
                           + roles.retry_note(rejection)),
                ctx.tape_tickers,
            )
            leaked = spoken_symbols(
                [a["msg"] for a in parsed.values()], ctx.tape_tickers)
            if self._verifier is None:
                # Reading a line is a classification, so it goes to the
                # cheapest capable backend rather than the panel's own model.
                self._verifier = AdviceVerifier(
                    self.backends.get("advice_verifier")
                    or self.backends.get("consistency_critic")
                    or self.backends["advisors"],
                    ctx.tape_tickers, cache=self.cache)
            off_pick = advisors_off_pick(
                parsed, references, ctx.tape_tickers,
                self._verifier.recommended)
            if not leaked and not off_pick:
                break
            rejection = list(off_pick) + (
                [name_violation(leaked)] if leaked else [])
        if leaked:
            violations.append("advisors " + name_violation(leaked))
            for advisor in parsed.values():
                advisor["msg"] = speak_company_names(
                    advisor["msg"], ctx.tape_tickers)
        violations.extend(off_pick)

        panel = AdvisorPanel(
            utility_advisor=AdvisorTurn(
                msg=parsed["utility_advisor"]["msg"], rank=references.utility_rank),
            momentum_advisor=AdvisorTurn(
                msg=parsed["momentum_advisor"]["msg"], rank=references.momentum_rank),
            safety_advisor=AdvisorTurn(
                msg=parsed["safety_advisor"]["msg"], rank=references.safety_rank),
        )

        n_regen = 0
        attempt_faults: List[str] = []
        rejection = []
        # The investor answers the advice that was just given, so the panel's
        # prose goes into their evidence -- never its ranks, which are labels.
        user_bundle = ev.for_user_realizer(
            ctx, step, mode,
            advisor_msgs={role: advisor["msg"] for role, advisor in parsed.items()},
        )
        user_parsed: Dict[str, str] = {}

        while True:
            user_parsed = roles.parse_user_turn(
                self._call("user_realizer", user_bundle, provenance,
                           salt=f"step{step}#{n_regen}", use_cache=n_regen == 0,
                           system_override=roles.system_prompt("user_realizer")
                           + roles.decision_instruction(mode)
                           + roles.retry_note(rejection)
                           + (openings_used(ctx) if rejection else ""),
                           ),
                ctx.tape_tickers,
            )

            critique = roles.parse_critique(
                self._call("consistency_critic",
                           ev.for_consistency_critic(ctx, step, draft=user_parsed),
                           provenance, salt=f"step{step}#{n_regen}")
            )
            decision = roles.parse_coordinator(
                self._call("coordinator",
                           ev.for_coordinator(ctx, step, user_parsed, critique),
                           provenance, salt=f"step{step}#{n_regen}")
            )

            leaked = spoken_symbols([user_parsed["msg"]], ctx.tape_tickers)
            unnamed = _unnamed_choice(ctx, step, mode, user_parsed["msg"])
            # These describe the attempt in hand. Accumulating them across
            # attempts leaves a turn that was fixed on retry looking faulty,
            # because the record then carries the reason an earlier draft was
            # thrown away.
            repeated = _repeats_an_earlier_turn(ctx, user_parsed["msg"])
            said = _forbidden_terms(
                [user_parsed["msg"]] + [a["msg"] for a in parsed.values()])
            benchmark_words = (
                [f"the turn uses benchmark vocabulary a reader must never see: "
                 + ", ".join(said)] if said else [])
            aloof = _ignores_the_panel(
                user_parsed["msg"],
                {advocated_asset(a["msg"], ctx.tape_tickers)
                 for a in parsed.values()},
                ctx.tape_tickers)
            attempt_faults = (list(critique["violations"]) + benchmark_words
                              + [f for f in (unnamed, repeated, aloof) if f])
            if (decision["accept"] and critique["ok"] and not leaked
                    and not unnamed and not repeated and not aloof
                    and not said):
                attempt_faults = []
                break
            if n_regen >= self.max_regenerations:
                break
            rejection = attempt_faults
            n_regen += 1

        violations.extend(attempt_faults)
        if leaked:
            violations.append("user " + name_violation(leaked))
            user_parsed["msg"] = speak_company_names(
                user_parsed["msg"], ctx.tape_tickers)

        if mode == "realization":
            choice = ctx.observed_choices[step]
            choice_source = "human_ground_truth"
        else:
            choice = user_parsed["choice"] or references.revealed_rank[0]
            choice_source = "simulated"

        return StepRecord(
            step=step,
            date="",
            market_snapshot=ctx.snapshots_by_step[step],
            preference_used_in_generation=ctx.preference,
            advisor_panel=panel,
            user_turn=UserTurn(
                msg=user_parsed["msg"], choice=choice, choice_source=choice_source),
            critic=CriticReport(violations=violations, n_regenerations=n_regen),
            provenance=provenance,
        )
