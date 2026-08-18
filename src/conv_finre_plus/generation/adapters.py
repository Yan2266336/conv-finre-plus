"""Adapters from pre-existing output formats to the canonical schema."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..common.schemas import (
    AdvisorPanel,
    AdvisorTurn,
    Conversation,
    GenerationInfo,
    MarketInfo,
    PreferenceEstimate,
    SnapshotEntry,
    SourceInfo,
    StepRecord,
    UserTurn,
)

ONBOARDING_MARKER = "The onboarding is complete. A panel of experts has joined."


def _load(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _money(value: Any) -> float:
    return float(re.sub(r"[^0-9.\-]", "", str(value)))


def _percent(value: Any) -> float:
    return float(str(value).strip().rstrip("%")) / 100.0


def _snapshot_entry(raw: Dict[str, Any]) -> SnapshotEntry:
    return SnapshotEntry(
        mu=float(raw["mu"]),
        var=float(raw["var"]),
        mdd=float(raw["mdd"]),
        ret_7d=_percent(raw["7d_ret"]),
        vol=float(raw["vol"]),
        current_price=_money(raw["current_price"]),
        price_trend=[_money(p) for p in raw["price_trend"]],
    )


def _split_onboarding(history: List[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], int]:
    for idx, msg in enumerate(history):
        if msg.get("role") == "system" and ONBOARDING_MARKER in msg.get("content", ""):
            onboarding = [
                {"role": str(m["role"]), "content": str(m["content"])}
                for m in history[:idx]
            ]
            return onboarding, idx
    raise ValueError("onboarding marker not found in legacy history")


def from_legacy_user_conversation(
    history_path: str | Path,
    select_path: str | Path,
    user_id: str,
    user_name: str = "",
    tape_id: str = "legacy",
    arch: str = "single_agent",
) -> Conversation:
    history = _load(history_path)
    selections = _load(select_path)
    onboarding, _ = _split_onboarding(history)

    steps: List[StepRecord] = []
    candidates: List[str] = []
    for item in selections:
        snapshot = {t: _snapshot_entry(v) for t, v in item["market_snapshot"].items()}
        candidates = sorted(snapshot)
        dna = item.get("calibrated_dna", {})
        panel = item["advisor_panel"]
        steps.append(
            StepRecord(
                step=int(item["step"]),
                date=str(item.get("date", "")),
                market_snapshot=snapshot,
                preference_used_in_generation=PreferenceEstimate(
                    protocol="oracle",
                    sign="constrained",
                    lambda_value=float(dna.get("lambda", 0.0)),
                    gamma_value=float(dna.get("gamma", 0.0)),
                    n_evidence_steps=len(selections),
                ),
                advisor_panel=AdvisorPanel(
                    utility_advisor=AdvisorTurn(
                        msg=panel["utility_advisor"]["msg"],
                        rank=list(panel["utility_advisor"]["rank"])),
                    momentum_advisor=AdvisorTurn(
                        msg=panel["momentum_advisor"]["msg"],
                        rank=list(panel["momentum_advisor"]["rank"])),
                    safety_advisor=AdvisorTurn(
                        msg=panel["safety_advisor"]["msg"],
                        rank=list(panel["safety_advisor"]["rank"])),
                ),
                user_turn=UserTurn(
                    msg=item["user_turn"]["msg"],
                    choice=item["user_turn"]["choice"],
                    choice_source="human_ground_truth",
                ),
            )
        )

    return Conversation(
        user_id=user_id,
        user_name=user_name or user_id,
        source=SourceInfo(kind="human", run_idx=0),
        generation=GenerationInfo(
            arch=arch, mode="realization", config_fingerprint="legacy:notebook"
        ),
        market=MarketInfo(tape_id=tape_id, regime="base", candidates=candidates),
        onboarding=onboarding,
        steps=steps,
    )


def from_multi_llm_finre_output(
    full_conversation_path: str | Path,
    user_name_to_id: Optional[Dict[str, str]] = None,
) -> Conversation:
    """Convert `outputs/<run>/<user>/full_conversation.json` to canonical form."""
    raw = _load(full_conversation_path)
    dna = raw.get("calibrated_dna", {})
    name = raw.get("user_name", "")
    user_id = (user_name_to_id or {}).get(name, raw.get("user_id", "user_00"))

    steps: List[StepRecord] = []
    candidates: List[str] = []
    for item in raw.get("step_dialogues", []):
        snapshot = {t: _snapshot_entry(v) for t, v in item["market_snapshot"].items()}
        candidates = sorted(snapshot)
        ranks = item.get("internal_ground_truth_rankings", {})
        panel = item["advisor_panel"]
        steps.append(
            StepRecord(
                step=int(item["step"]),
                date=str(item.get("date", "")),
                market_snapshot=snapshot,
                preference_used_in_generation=PreferenceEstimate(
                    protocol="oracle",
                    sign="constrained",
                    lambda_value=float(dna.get("lambda_value", 0.0)),
                    gamma_value=float(dna.get("gamma_value", 0.0)),
                    n_evidence_steps=len(raw.get("step_dialogues", [])),
                ),
                advisor_panel=AdvisorPanel(
                    utility_advisor=AdvisorTurn(
                        msg=panel["utility"]["advisor_message"],
                        rank=list(ranks.get("utility", candidates))),
                    momentum_advisor=AdvisorTurn(
                        msg=panel["momentum"]["advisor_message"],
                        rank=list(ranks.get("return", candidates))),
                    safety_advisor=AdvisorTurn(
                        msg=panel["risk"]["advisor_message"],
                        rank=list(ranks.get("volatility", candidates))),
                ),
                user_turn=UserTurn(
                    msg=item["user_turn"]["user_message"],
                    choice=item["user_turn"].get("chosen_asset") or "",
                    choice_source="human_ground_truth",
                ),
            )
        )

    return Conversation(
        user_id=user_id,
        user_name=name or user_id,
        source=SourceInfo(kind="human", run_idx=0),
        generation=GenerationInfo(
            arch="multi_agent", mode="realization",
            config_fingerprint="legacy:multi_llm_finre",
        ),
        market=MarketInfo(tape_id="legacy", regime="base", candidates=candidates),
        onboarding=[
            {"role": str(t.get("role", "user")), "content": str(t.get("content", ""))}
            for t in raw.get("onboarding_history", [])
        ],
        steps=steps,
    )
