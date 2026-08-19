"""Pre-generation data checks.

A participant whose questionnaire name does not match any trajectory filename
is silently skipped by the loader. At 10 users that is noticeable; at 50 it is
not, and the cohort quietly shrinks. These checks make every such mismatch an
explicit, itemised report before any API call is paid for.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from ..common.config import GenerationRunConfig
from ..common.market import build_tape_from_raw_json
from ..common.questionnaire import load_questionnaire, normalize_name
from ..common.tickers import unknown_tickers
from ..common.trajectory_files import participant_name


@dataclass
class PreflightReport:
    n_questionnaire_rows: int = 0
    n_trajectory_files: int = 0
    n_matched: int = 0
    unmatched_questionnaire: List[str] = field(default_factory=list)
    unmatched_trajectories: List[str] = field(default_factory=list)
    step_counts: Dict[str, int] = field(default_factory=dict)
    asset_sets: Dict[str, List[str]] = field(default_factory=dict)
    tape_tickers: List[str] = field(default_factory=list)
    tape_steps: int = 0
    problems: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def render(self) -> str:
        lines = [
            f"questionnaire rows : {self.n_questionnaire_rows}",
            f"trajectory files   : {self.n_trajectory_files}",
            f"matched            : {self.n_matched}",
            f"market tape        : {self.tape_steps} steps, "
            f"{len(self.tape_tickers)} tickers",
        ]
        if self.unmatched_questionnaire:
            lines.append("questionnaire names with no trajectory file:")
            lines += [f"  - {n}" for n in self.unmatched_questionnaire]
        if self.unmatched_trajectories:
            lines.append("trajectory files with no questionnaire row:")
            lines += [f"  - {n}" for n in self.unmatched_trajectories]
        if self.step_counts:
            counts = sorted(set(self.step_counts.values()))
            lines.append(f"steps per participant: {counts}")
        lines.append("PASS" if self.ok else f"{len(self.problems)} problem(s):")
        lines += [f"  ! {p}" for p in self.problems]
        return "\n".join(lines)


def preflight(cfg: GenerationRunConfig) -> PreflightReport:
    report = PreflightReport()

    tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
    report.tape_tickers = list(tape.tickers)
    report.tape_steps = tape.n_steps

    # Dialogue names companies, not symbols. A ticker with no name on file
    # would appear as a bare symbol in prose that is meant to sound spoken.
    missing_names = unknown_tickers(tape.tickers)
    if missing_names:
        report.problems.append(
            f"no company name on file for {missing_names}; add them to "
            f"common.tickers.COMPANY_ALIASES or the dialogue will use bare "
            f"symbols for those assets")

    frame = load_questionnaire(cfg.questionnaire_path)
    if "Name" not in frame.columns:
        report.problems.append("questionnaire has no 'Name' column")
        return report
    names = {normalize_name(n): str(n).strip() for n in frame["Name"].dropna()}
    report.n_questionnaire_rows = len(frame)

    by_name: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(cfg.trajectories_dir,
                                              "run_summary_*.json"))):
        name = participant_name(path)
        if name is None:
            report.problems.append(
                f"cannot read a participant name from filename: "
                f"{os.path.basename(path)}")
            continue
        by_name[normalize_name(name)] = path
    report.n_trajectory_files = len(by_name)

    matched = set(names) & set(by_name)
    report.n_matched = len(matched)
    report.unmatched_questionnaire = sorted(names[k] for k in set(names) - matched)
    report.unmatched_trajectories = sorted(
        os.path.basename(by_name[k]) for k in set(by_name) - matched)

    if report.unmatched_questionnaire:
        report.problems.append(
            f"{len(report.unmatched_questionnaire)} questionnaire row(s) have no "
            f"matching trajectory file and would be silently skipped")
    if report.unmatched_trajectories:
        report.problems.append(
            f"{len(report.unmatched_trajectories)} trajectory file(s) have no "
            f"matching questionnaire row and would be silently skipped")

    tickers = set(tape.tickers)
    for key in sorted(matched):
        summary = json.loads(Path(by_name[key]).read_text(encoding="utf-8"))
        selections = [s for s in summary.get("selections", [])
                      if int(s["step"]) <= cfg.max_steps]
        report.step_counts[names[key]] = len(selections)

        assets = sorted({str(s["asset"]) for s in selections})
        report.asset_sets[names[key]] = assets
        unknown = sorted(set(assets) - tickers)
        if unknown:
            report.problems.append(
                f"{names[key]} chose tickers absent from the market tape: {unknown}")
        if len(selections) != cfg.max_steps:
            report.problems.append(
                f"{names[key]} has {len(selections)} selections, expected "
                f"{cfg.max_steps}")
    return report
