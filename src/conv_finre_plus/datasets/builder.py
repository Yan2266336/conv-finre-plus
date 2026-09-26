"""Assemble evaluation records for one experimental condition (spec §6.2)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from ..common.market import MarketTape
from ..common.preference import ChoiceObservation
from ..common.schemas import Conversation
from .conditions import Condition
from .counterfactual import applied_shift, intervened_questionnaire_score, profile_block
from .history import HistoryContext, build_history_messages, pick_wrong_user
from .instructions import build_step_instruction
from .labels import LabelBuilder
from .render import messages_to_prompt_text


@dataclass
class DatasetInputs:
    conversations: Dict[str, Conversation]
    tape: MarketTape
    trajectories: Dict[str, List[ChoiceObservation]]
    priors: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    risk_scores: Dict[str, Dict[str, float]] = field(default_factory=dict)


def _label_builder(
    inputs: DatasetInputs, user_id: str, condition: Condition
) -> LabelBuilder:
    score = None
    if condition.utility_model == "questionnaire_ordinal":
        score = intervened_questionnaire_score(
            inputs.risk_scores.get(user_id, {}), condition.counterfactual
        )
    return LabelBuilder(
        tape=inputs.tape,
        tickers=inputs.tape.tickers,
        trajectory=inputs.trajectories[user_id],
        prior=inputs.priors.get(user_id, (0.0, 0.0)),
        utility_model=condition.utility_model,
        pref_protocol=condition.pref_protocol,
        questionnaire_score=score,
    )


def build_condition_records(
    inputs: DatasetInputs, condition: Condition
) -> List[Dict[str, Any]]:
    tape = inputs.tape
    tickers = tape.tickers
    records: List[Dict[str, Any]] = []

    for user_id, conversation in inputs.conversations.items():
        labels = _label_builder(inputs, user_id, condition)
        ctx = HistoryContext(
            conversation=conversation,
            donors={u: c for u, c in inputs.conversations.items() if u != user_id},
            utility_ranks_by_step={
                s.step: labels.for_step(s.step)["utility_rank"]
                for s in conversation.steps
            },
        )

        # Profile interventions are shown to the model as a structured block;
        # the "profile" control carries the same block unedited. "none" shows no
        # block, so every existing condition renders exactly as it did.
        risk = inputs.risk_scores.get(user_id, {})
        profile = (None if condition.counterfactual == "none"
                   else profile_block(risk, condition.counterfactual))
        shift = (None if condition.counterfactual == "none"
                 else applied_shift(risk, condition.counterfactual))

        for step_record in conversation.steps:
            step = step_record.step
            messages = list(
                build_history_messages(
                    condition.history, ctx, step, seed=condition.seed
                )
            ) + [
                build_step_instruction(
                    tape.snapshot(step), tickers, step,
                    tape.date_of(step), condition.history,
                    profile=profile,
                )
            ]
            record = {
                "id": f"{user_id}_step_{step}",
                "user_id": user_id,
                "step": step,
                "date": tape.date_of(step),
                "messages": messages,
                "labels": labels.for_step(step),
                "meta": {
                    "candidate_tickers": list(tickers),
                    "condition": condition.as_dict(),
                    "tape_id": tape.tape_id,
                    "source_kind": conversation.source.kind,
                    "gen_arch": conversation.generation.arch,
                    "choice_sources": sorted(
                        {s.user_turn.choice_source for s in conversation.steps}
                    ),
                    "own_past_choices": {
                        str(s.step): s.user_turn.choice
                        for s in conversation.steps
                        if s.step < step
                    },
                    # Provenance for the wrong-user leakage gate.
                    "own_turn_texts": [
                        s.user_turn.msg for s in conversation.steps if s.step < step
                    ],
                    "donor_user_id": (
                        pick_wrong_user(user_id, list(ctx.donors), seed=condition.seed)
                        if condition.history == "wrong_user" and ctx.donors
                        else None
                    ),
                },
            }
            if shift is not None:
                record["meta"]["intervention"] = shift
            record["prompt"] = messages_to_prompt_text(messages)
            records.append(record)

    return records


def write_jsonl(records: Sequence[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
