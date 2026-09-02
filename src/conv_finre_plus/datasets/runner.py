"""Config -> inputs -> per-condition jsonl + manifest."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..common.config import DatasetRunConfig
from ..common.market import build_tape_from_raw_json
from ..common.preference import (
    PRIOR_SOURCES,
    build_trajectory,
    fit_loo_population_priors,
    fit_loo_priors,
    fit_map,
)
from ..common.questionnaire import encode_risk_features, load_questionnaire
from ..common.schemas import Conversation
from ..generation.adapters import from_legacy_user_conversation
from .builder import DatasetInputs, build_condition_records, write_jsonl
from .conditions import expand, primary_condition
from .leakage import check_records


def _load_canonical(directory: str) -> Dict[str, Conversation]:
    out: Dict[str, Conversation] = {}
    for path in sorted(Path(directory).glob("*.json")):
        if path.name == "run_manifest.json":
            continue
        conv = Conversation.model_validate_json(path.read_text(encoding="utf-8"))
        out[conv.user_id] = conv
    return out


def _load_legacy(directory: str) -> Dict[str, Conversation]:
    out: Dict[str, Conversation] = {}
    for path in sorted(Path(directory).glob("*_conversation_history.json")):
        user_id = path.name.removesuffix("_conversation_history.json")
        select = path.parent / f"{user_id}_conversation_select.json"
        if select.exists():
            out[user_id] = from_legacy_user_conversation(
                path, select, user_id=user_id, user_name=user_id
            )
    return out


def load_inputs(cfg: DatasetRunConfig) -> DatasetInputs:
    conversations: Dict[str, Conversation] = {}
    if cfg.conversations_dir:
        conversations.update(_load_canonical(cfg.conversations_dir))
    if cfg.legacy_user_conversation_dir:
        conversations.update(_load_legacy(cfg.legacy_user_conversation_dir))
    if not conversations:
        raise ValueError("no conversations found; check the configured directories")

    tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)

    trajectories: Dict[str, Any] = {}
    oracle: Dict[str, Tuple[float, float]] = {}
    for user_id, conv in conversations.items():
        selections = [
            {"step": s.step, "asset": s.user_turn.choice}
            for s in conv.steps
            if s.step <= cfg.max_steps and s.user_turn.choice
        ]
        traj = build_trajectory(tape, selections, tape.tickers)
        trajectories[user_id] = traj
        oracle[user_id] = fit_map(traj, sign="constrained")

    # Questionnaire risk features, aligned to users by the numeric suffix of
    # the user id -- User_i was defined as questionnaire row i.
    # Sorting the ids as strings would put User_10 before User_2, which is
    # harmless at 10 users and silently wrong at 50.
    encoded = encode_risk_features(load_questionnaire(cfg.questionnaire_path))
    risk_scores: Dict[str, Dict[str, float]] = {}
    index_by_user: Dict[str, Any] = {}
    for user_id in conversations:
        suffix = user_id.rsplit("_", 1)[-1]
        if not suffix.isdigit():
            continue
        position = int(suffix)
        if position >= len(encoded):
            continue
        row = encoded.iloc[position]
        risk_scores[user_id] = {k: float(v) for k, v in row.items()}
        index_by_user[user_id] = encoded.index[position]

    priors: Dict[str, Tuple[float, float]] = {}
    if cfg.prior_source == "population_loo":
        if len(oracle) >= 2:
            priors = fit_loo_population_priors(oracle)
    elif cfg.prior_source == "questionnaire_loo":
        if len(index_by_user) >= 2:
            feature_frame = encoded.loc[list(index_by_user.values())].copy()
            feature_frame.index = list(index_by_user.keys())
            priors = fit_loo_priors(
                feature_frame, {u: oracle[u] for u in index_by_user})
    elif cfg.prior_source != "zero":
        raise ValueError(
            f"unknown prior_source {cfg.prior_source!r}; expected one of "
            f"{PRIOR_SOURCES}")
    for user_id in conversations:
        priors.setdefault(user_id, (0.0, 0.0))
        risk_scores.setdefault(user_id, {})

    return DatasetInputs(
        conversations=conversations,
        tape=tape,
        trajectories=trajectories,
        priors=priors,
        risk_scores=risk_scores,
    )



def _link_main(root: Path, condition, written) -> Optional[str]:
    """Point `main.jsonl` at the baseline condition, replacing any older link.

    A condition file is named by all eight of its axes, so a directory of them
    is fifteen names differing in one field each -- unreadable by eye, and the
    question "which one is the experiment" has to be answerable without a
    document. A link rather than a copy, so a rebuild cannot leave the short
    name holding last week's data, and so the condition keeps the one name the
    configs and the output directories are keyed on.
    """
    link = root / "main.jsonl"
    if link.is_symlink() or link.exists():
        link.unlink()
    if condition is None:
        return None
    filename = f"{condition.slug()}.jsonl"
    if filename not in written:
        return None
    link.symlink_to(filename)
    return filename


class DatasetRunner:
    def __init__(self, cfg: DatasetRunConfig) -> None:
        self.cfg = cfg

    def run(self) -> Dict[str, Any]:
        cfg = self.cfg
        inputs = load_inputs(cfg)
        conditions = expand(cfg.conditions, max_conditions=cfg.max_conditions)

        root = Path(cfg.output_dir) / cfg.run_name
        root.mkdir(parents=True, exist_ok=True)

        entries: List[Dict[str, Any]] = []
        for condition in conditions:
            records = build_condition_records(inputs, condition)
            violations = check_records(records, condition)
            filename = f"{condition.slug()}.jsonl"

            if violations:
                entries.append({
                    "condition": condition.as_dict(),
                    "file": None,
                    "n_records": len(records),
                    "leakage_violations": len(violations),
                    "valid": False,
                    "violation_sample": [
                        {"id": v.record_id, "kind": v.kind, "detail": v.detail}
                        for v in violations[:5]
                    ],
                })
                continue

            write_jsonl(records, root / filename)
            entries.append({
                "condition": condition.as_dict(),
                "file": filename,
                "n_records": len(records),
                "leakage_violations": 0,
                "valid": True,
            })

        written = {e["file"] for e in entries if e["file"]}
        main_file = _link_main(root, primary_condition(cfg.conditions), written)

        manifest = {
            "run_name": cfg.run_name,
            "tape_id": inputs.tape.tape_id,
            "n_users": len(inputs.conversations),
            # The baseline under a name a person can pick out of the directory.
            "main_file": main_file,
            "conditions": entries,
        }
        (root / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest
