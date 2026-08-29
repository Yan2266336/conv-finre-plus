"""Wires config -> contexts -> pipeline -> canonical conversations."""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime
from dataclasses import dataclass
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..common.cache import ContentCache, content_hash
from ..common.config import GenerationRunConfig
from ..common.market import build_tape_from_raw_json
from ..common.preference import build_trajectory, estimate_preference, fit_map
from ..common.pseudonyms import (
    contains_any_name, pseudonym_for, scrub_profile, write_map,
)
from ..common.questionnaire import load_questionnaire, normalize_name, profile_dict
from ..common.trajectory_files import discover_trajectories
from ..common.references import build_reference_views
from ..common.tickers import company_name
from ..common.schemas import Conversation, GenerationInfo, MarketInfo, SourceInfo
from .evidence import GenerationContext
from .pipeline_multi import MultiAgentPipeline
from .pipeline_single import SingleAgentPipeline
from .roles import ROLE_NAMES

_MOCK_ADVISORS = (
    "utility: This looks like the most balanced option for you ({u}).\n"
    "momentum: This name has the strongest recent run ({m}).\n"
    "risk: This is the steadiest choice available ({s}).\n"
)
_MOCK_ONBOARDING = (
    "advisor: Tell me about your work and your situation.\n"
    "user: I have a steady job and I am cautious with money.\n"
    "advisor: How would you react to a sharp drop?\n"
    "user: I would hold, but I would be anxious about it.\n"
)


class MockBackend:
    """Deterministic offline backend so the whole pipeline is testable."""

    name = "mock"
    model = "mock"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            payload = json.loads(user_prompt)
        except json.JSONDecodeError:
            payload = {}
        # The single-agent arm sends its two sections under these keys; every
        # other role sends its own payload at the top level.
        advisor_view = payload.get("panel_sees", payload)
        user_view = payload.get("investor_sees", payload)
        candidates = (
            advisor_view.get("candidates")
            or user_view.get("candidates")
            or payload.get("candidates")
            or ["AMZN"]
        )

        if "onboarding interview" in system_prompt:
            return _MOCK_ONBOARDING
        if "You audit a draft" in system_prompt:
            return '{"ok": true, "violations": []}'
        if "whether a drafted advisory turn is acceptable" in system_prompt:
            return '{"accept": true, "reason": "ok"}'
        if "panel of three financial advisors" in system_prompt:
            return _MOCK_ADVISORS.format(
                u=candidates[0], m=candidates[-1], s=candidates[0])
        if "a three-advisor panel, then the investor" in system_prompt:
            picks = advisor_view.get("your_pick") or {}
            choice = user_view.get("recorded_choice") or candidates[0]
            return json.dumps({
                "utility_advisor":
                    f"{picks.get('utility_advisor', candidates[0])} is the "
                    "balanced call this week.",
                "momentum_advisor":
                    f"{picks.get('momentum_advisor', candidates[-1])} has the "
                    "strongest recent run.",
                "safety_advisor":
                    f"{picks.get('safety_advisor', candidates[0])} is the "
                    "calmest name on the list.",
                "user": f"I will go with {choice} this week.",
            })
        if "bounded persona cues" in system_prompt:
            return "A cautious investor with steady income and limited experience."
        if "faithful natural language" in system_prompt:
            return "Prices drifted modestly higher across the week."
        # user_realizer
        choice = user_view.get("recorded_choice") or candidates[0]
        return f"I will go with {choice} this week."


# Rate limits and 5xx are routine at this scale, and none of the providers
# retry on their own. A full run is roughly 5,800 calls spread over four
# vendors, so without this a single transient blip discards the whole batch.
_TRANSIENT = (429, 500, 502, 503, 504, 529)
_TRANSIENT_TEXT = (
    "rate limit", "overloaded", "unavailable", "timeout", "timed out",
    "high demand", "temporarily", "connection reset", "connection error",
    "internal server error", "bad gateway", "try again",
)


# A 429 usually means "slow down", but it also carries "you are out of
# credits", which no amount of backing off will fix. Waiting through five
# attempts there only delays the failure and buries its cause in the log.
_PERMANENT_TEXT = (
    "insufficient_quota", "credit_balance_exhausted", "no credits remaining",
    "exceeded your current quota", "billing", "payment required",
)


def _is_transient(error: Exception) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    if any(marker in text for marker in _PERMANENT_TEXT):
        return False
    for attr in ("status_code", "code", "http_status"):
        value = getattr(error, attr, None)
        if isinstance(value, int) and value in _TRANSIENT:
            return True
    if any(str(code) in text for code in _TRANSIENT):
        return True
    return any(marker in text for marker in _TRANSIENT_TEXT)


class ProviderBackend:
    """Adapts a multi_llm_finre provider to the pipeline's backend protocol.

    Supplies the name/model attributes the cache keys on, so a change of model
    invalidates cached generations instead of silently reusing them, and adds
    the retry the providers themselves do not do.
    """

    def __init__(
        self, provider: Any, name: str, model: str,
        max_attempts: int = 5, base_delay: float = 2.0,
    ) -> None:
        self._provider = provider
        self.name = name
        self.model = model
        self.max_attempts = max_attempts
        self.base_delay = base_delay

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self._provider.generate(
                    system_prompt=system_prompt, user_prompt=user_prompt)
            except Exception as error:  # noqa: BLE001 - vendor SDKs differ
                if attempt == self.max_attempts or not _is_transient(error):
                    raise
                delay = self.base_delay * (2 ** (attempt - 1))
                print(f"  [{self.name}/{self.model}] {type(error).__name__}: "
                      f"retrying in {delay:.0f}s "
                      f"(attempt {attempt}/{self.max_attempts})", flush=True)
                time.sleep(delay)
        raise AssertionError("unreachable")


def _default_backend_factory(spec: Dict[str, Any]) -> Any:
    """Build a backend from a role's config block.

    Accepts the same model block shape as the legacy multi_llm_finre configs,
    so an existing provider/model/api_key stanza can be pasted straight in.
    """
    spec = dict(spec or {})
    provider = spec.get("provider", "mock")
    if provider == "mock":
        return MockBackend()

    from ..common.schemas import SCHEMA_VERSION  # noqa: F401  (package guard)
    from multi_llm_finre.providers.factory import build_provider
    from multi_llm_finre.schemas import ModelConfig

    model_cfg = ModelConfig.model_validate(spec)
    return ProviderBackend(
        build_provider(model_cfg), name=provider, model=model_cfg.model)


@dataclass
class UserCase:
    user_id: str
    name: str
    profile: Dict[str, Any]
    selections: List[Dict[str, Any]]
    # Kept only to write the private mapping file; never handed to a model.
    real_name: str = ""


def _discover_trajectories(directory: str) -> Dict[str, str]:
    return discover_trajectories(directory)


def build_contexts(
    cfg: GenerationRunConfig,
) -> List[Tuple[UserCase, GenerationContext]]:
    tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
    df = load_questionnaire(cfg.questionnaire_path)
    traj_map = _discover_trajectories(cfg.trajectories_dir)

    pairs: List[Tuple[UserCase, GenerationContext]] = []
    for idx, row in df.iterrows():
        name = str(row.get("Name", "")).strip()
        key = normalize_name(name)
        if key not in traj_map:
            continue
        summary = json.loads(Path(traj_map[key]).read_text(encoding="utf-8"))
        selections = [
            s for s in summary["selections"] if int(s["step"]) <= cfg.max_steps
        ]

        # The real name is used to find this participant's trajectory and then
        # dropped: what reaches the model, the transcript and the provider is
        # a pseudonym. Substituting afterwards would be too late on both counts.
        alias = pseudonym_for(int(idx))
        case = UserCase(
            user_id=f"User_{idx}",
            name=alias,
            real_name=name,
            profile=scrub_profile(profile_dict(row), alias),
            selections=selections,
        )
        traj = build_trajectory(tape, selections, tape.tickers, cfg.utility_model)
        preference = estimate_preference(
            cfg.pref_protocol, cfg.pref_sign, traj, step_t=cfg.max_steps + 1
        )
        pairs.append(
            (
                case,
                GenerationContext(
                    user_id=case.user_id,
                    user_name=case.name,
                    profile=case.profile,
                    tape_tickers=tape.tickers,
                    snapshots_by_step={
                        s: tape.snapshot(s) for s in range(1, cfg.max_steps + 1)
                    },
                    observed_choices={int(s["step"]): s["asset"] for s in selections},
                    preference=preference,
                    onboarding=[],
                    step_history=[],
                ),
            )
        )
    return pairs


class GenerationRunner:
    def __init__(
        self,
        cfg: GenerationRunConfig,
        backend_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> None:
        self.cfg = cfg
        self.cache = ContentCache(cfg.cache_dir)
        factory = backend_factory or _default_backend_factory
        if cfg.arch == "multi_agent":
            backends = {
                role: factory(cfg.backends.get(role, {"provider": "mock"}))
                for role in ROLE_NAMES
            }
            self.pipeline: Any = MultiAgentPipeline(
                backends, max_regenerations=cfg.max_regenerations, cache=self.cache
            )
        elif cfg.arch == "single_agent":
            backend = factory(cfg.backends.get("single_agent", {"provider": "mock"}))
            verifier_spec = cfg.backends.get("advice_verifier")
            self.pipeline = SingleAgentPipeline(
                backend, cache=self.cache,
                max_regenerations=cfg.max_regenerations,
                verifier_backend=factory(verifier_spec) if verifier_spec else None,
            )
        else:
            raise ValueError(f"unknown arch {cfg.arch!r}")

    def run(
        self, limit: Optional[int] = None, user_name: Optional[str] = None
    ) -> List[Conversation]:
        cfg = self.cfg
        tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
        pairs = build_contexts(cfg)
        if user_name:
            pairs = [p for p in pairs if p[0].name == user_name]
        if limit is not None:
            pairs = pairs[:limit]

        # The architecture is a directory level, not just part of a name: the
        # two arms are a paired experiment and their outputs must never be
        # mistaken for each other.
        root = Path(cfg.output_dir) / cfg.arch / cfg.run_name
        root.mkdir(parents=True, exist_ok=True)
        fingerprint = content_hash(cfg.model_dump())
        started_at = datetime.now().astimezone()
        run_id = f"{started_at:%Y%m%dT%H%M%S}-{fingerprint[7:15]}"

        conversations: List[Conversation] = []
        records: List[Dict[str, str]] = []

        for case, ctx in pairs:
            traj = build_trajectory(
                tape, case.selections, tape.tickers, cfg.utility_model
            )
            lam_c, gam_c = fit_map(traj, sign="constrained")
            lam_f, gam_f = fit_map(traj, sign="free")

            ctx.onboarding = self.pipeline.run_onboarding(ctx)
            steps = []
            for step in range(1, cfg.max_steps + 1):
                views = build_reference_views(
                    tape.snapshot(step), tape.tickers,
                    lam_c=lam_c, gam_c=gam_c, lam_f=lam_f, gam_f=gam_f,
                    utility_model=cfg.utility_model,
                )
                record = self.pipeline.run_step(ctx, step, cfg.mode, views)
                record.date = tape.date_of(step)
                steps.append(record)
                ctx.step_history.append(
                    {
                        "step": step,
                        "date": tape.date_of(step),
                        "user_message": record.user_turn.msg,
                        # By name, like everything else the roles are shown.
                        "chosen_asset": company_name(record.user_turn.choice),
                    }
                )

            conv = Conversation(
                user_id=case.user_id,
                user_name=case.name,
                source=SourceInfo(kind="human", run_idx=0),
                generation=GenerationInfo(
                    arch=cfg.arch, mode=cfg.mode,
                    config_fingerprint=fingerprint, run_id=run_id,
                ),
                market=MarketInfo(
                    tape_id=tape.tape_id, regime="base", candidates=tape.tickers
                ),
                onboarding=ctx.onboarding,
                steps=steps,
            )
            path = root / f"{case.user_id}.json"
            path.write_text(conv.model_dump_json(indent=2), encoding="utf-8")
            conversations.append(conv)
            records.append({"user_id": case.user_id, "file": path.name})
            ctx.step_history.clear()

        # A pseudonym that leaks the real name is worse than none, because the
        # output looks anonymised. Check the artefact itself rather than trust
        # that the substitution upstream was complete.
        real_names = [c.real_name for c, _ in pairs if c.real_name]
        for conv in conversations:
            found = contains_any_name(conv.model_dump_json(), real_names)
            if found is not None:
                raise RuntimeError(
                    f"{conv.user_id} names a real participant ({found!r}); "
                    "refusing to finish a run whose output is not anonymous"
                )
        write_map(
            {c.user_id: {"real": c.real_name, "pseudonym": c.name}
             for c, _ in pairs},
            str(Path(cfg.questionnaire_path).parent / "pseudonym_map.json"),
        )

        (root / "run_manifest.json").write_text(
            json.dumps(
                {
                    "run_name": cfg.run_name,
                    "run_id": run_id,
                    "config_fingerprint": fingerprint,
                    "tape_id": tape.tape_id,
                    "arch": cfg.arch,
                    "mode": cfg.mode,
                    "records": records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (root / "RUN_CONFIG.txt").write_text(
            self._describe_run(cfg, tape, conversations, started_at, fingerprint),
            encoding="utf-8",
        )
        return conversations

    def _describe_run(self, cfg, tape, conversations, started_at, fingerprint) -> str:
        """Human-readable record of what produced this batch.

        The manifest is for machines; this is for whoever opens the folder in
        six months and needs to know which models wrote these conversations
        without reconstructing it from a config that may since have changed.
        """
        finished_at = datetime.now().astimezone()
        lines = [
            "Conv-FinRe+ generation run",
            "=" * 60,
            f"run name          : {cfg.run_name}",
            f"architecture      : {cfg.arch}",
            f"mode              : {cfg.mode}",
            f"started           : {started_at.isoformat(timespec='seconds')}",
            f"finished          : {finished_at.isoformat(timespec='seconds')}",
            f"duration          : {finished_at - started_at}",
            f"config fingerprint: {fingerprint}",
            "",
            "Models",
            "-" * 60,
        ]
        for role in sorted(cfg.backends):
            spec = cfg.backends[role] or {}
            provider = spec.get("provider", "mock")
            lines.append(f"{role:<20} {provider}/{spec.get('model', 'mock')}")
            generation = spec.get("generation") or {}
            for key in sorted(generation):
                lines.append(f"{'':20}   {key} = {generation[key]}")
            if spec.get("base_url"):
                lines.append(f"{'':20}   base_url = {spec['base_url']}")

        choice_sources = sorted({s.user_turn.choice_source
                                 for c in conversations for s in c.steps})
        lines += [
            "",
            "Benchmark settings",
            "-" * 60,
            f"preference protocol : {cfg.pref_protocol}",
            f"preference sign     : {cfg.pref_sign}",
            f"utility model       : {cfg.utility_model}",
            f"steps per user      : {cfg.max_steps}",
            f"max regenerations   : {cfg.max_regenerations}",
            "",
            "Data",
            "-" * 60,
            f"questionnaire : {cfg.questionnaire_path}",
            f"trajectories  : {cfg.trajectories_dir}",
            f"market        : {cfg.market_json_path}",
            f"market tape   : {tape.tape_id} "
            f"({tape.n_steps} steps, {len(tape.tickers)} assets)",
            f"assets        : {', '.join(company_name(t) for t in tape.tickers)}",
            "",
            "Output",
            "-" * 60,
            f"participants  : {len(conversations)}",
            f"steps written : {sum(len(c.steps) for c in conversations)}",
            f"choice source : {', '.join(choice_sources)}",
            f"llm calls     : {self.cache.stats()['misses']} "
            f"(cache hits {self.cache.stats()['hits']})",
            "",
            "Secrets are read from .env and are deliberately not recorded here.",
            "",
        ]
        return "\n".join(lines)
