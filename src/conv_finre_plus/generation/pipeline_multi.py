"""Multi-agent conversation synthesis (spec §5.2)."""
from __future__ import annotations

from typing import Dict, List, Optional, Protocol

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
        for attempt in range(self.max_regenerations + 1):
            parsed = roles.parse_advisor_panel(
                self._call("advisors", advisor_bundle, provenance,
                           salt="" if attempt == 0 else f"step{step}#names{attempt}",
                           use_cache=attempt == 0),
                ctx.tape_tickers,
            )
            leaked = spoken_symbols(
                [a["msg"] for a in parsed.values()], ctx.tape_tickers)
            off_pick = roles.advisors_off_pick(parsed, references, ctx.tape_tickers)
            if not leaked and not off_pick:
                break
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
                           + roles.decision_instruction(mode)),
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
            if decision["accept"] and critique["ok"] and not leaked:
                break
            violations.extend(critique["violations"])
            if n_regen >= self.max_regenerations:
                break
            n_regen += 1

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
