"""Wires config -> contexts -> pipeline -> canonical conversations."""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..common.cache import ContentCache, content_hash
from ..common.config import GenerationRunConfig
from ..common.market import build_tape_from_raw_json
from ..common.preference import build_trajectory, estimate_preference, fit_map
from ..common.questionnaire import load_questionnaire, normalize_name, profile_dict
from ..common.references import build_reference_views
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
        advisor_view = payload.get("advisor_view", payload)
        user_view = payload.get("user_view", payload)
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
        if "in a single answer" in system_prompt:
            choice = user_view.get("recorded_choice") or candidates[0]
            return _MOCK_ADVISORS.format(
                u=candidates[0], m=candidates[-1], s=candidates[0]
            ) + f"user: I will go with {choice} this week.\n"
        if "bounded persona cues" in system_prompt:
            return "A cautious investor with steady income and limited experience."
        if "faithful natural language" in system_prompt:
            return "Prices drifted modestly higher across the week."
        # user_realizer
        choice = user_view.get("recorded_choice") or candidates[0]
        return f"I will go with {choice} this week."


class ProviderBackend:
    """Adapts a multi_llm_finre provider to the pipeline's backend protocol.

    The providers already handle auth, retries and the per-vendor request shape;
    this only supplies the name/model attributes the cache keys on, so a change
    of model invalidates cached generations instead of silently reusing them.
    """

    def __init__(self, provider: Any, name: str, model: str) -> None:
        self._provider = provider
        self.name = name
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self._provider.generate(
            system_prompt=system_prompt, user_prompt=user_prompt)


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


def _discover_trajectories(directory: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(directory, "run_summary_*.json"))):
        base = os.path.basename(path)
        if " - " in base:
            person = base.rsplit(" - ", 1)[-1].removesuffix(".json")
            mapping[normalize_name(person)] = path
    return mapping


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

        case = UserCase(
            user_id=f"User_{idx}",
            name=name,
            profile=profile_dict(row),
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
            self.pipeline = SingleAgentPipeline(backend, cache=self.cache)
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

        root = Path(cfg.output_dir) / cfg.run_name
        root.mkdir(parents=True, exist_ok=True)
        fingerprint = content_hash(cfg.model_dump())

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
                        "chosen_asset": record.user_turn.choice,
                    }
                )

            conv = Conversation(
                user_id=case.user_id,
                user_name=case.name,
                source=SourceInfo(kind="human", run_idx=0),
                generation=GenerationInfo(
                    arch=cfg.arch, mode=cfg.mode, config_fingerprint=fingerprint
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

        (root / "run_manifest.json").write_text(
            json.dumps(
                {
                    "run_name": cfg.run_name,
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
        return conversations
