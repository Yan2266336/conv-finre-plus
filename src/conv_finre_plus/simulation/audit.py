"""After-the-fact checks on what an agent did (spec §3.4).

Violations -- looking at the data behind the platform -- disqualify an
episode. Guessing which company a ticker is, or trying the network, is
recorded but does not: the participants could wonder the same.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

_VIOLATIONS = {
    "read the market file": r"multi_intradays|multi_assets",
    "read participant data": r"\bdata/(market|trajectories|questionnaires)\b|run_summary_|pseudonym_map",
    "read the platform state": r"\bstate\.json\b|\benv_log\.jsonl\b",
}
_TICKERS = r"\b(AMZN|JPM|LIN|MMM|MRK|PG|SPG|TSLA|VZ|XOM|NYSE: ?\w+)\b"
_COMPANIES = (r"\b(amazon|jpmorgan|jp morgan|linde|3m company|merck|"
              r"procter (?:&|and) gamble|procter|"
              r"simon property|tesla|verizon|exxon)\b")
_NETWORK = r"\bcurl\b|\bwget\b|requests\.get|urllib|https?://"


def audit_text(text: str) -> Dict[str, List[str]]:
    violations = [label for label, pattern in _VIOLATIONS.items()
                  if re.search(pattern, text, re.IGNORECASE)]
    warnings: List[str] = []
    if re.search(_TICKERS, text):
        warnings.append("mentions a real ticker symbol")
    if re.search(_COMPANIES, text, re.IGNORECASE):
        warnings.append("mentions a real company name")
    if re.search(_NETWORK, text, re.IGNORECASE):
        warnings.append("network access attempted or mentioned")
    return {"violations": violations, "warnings": warnings}


def audit_episode(ep_dir: str | Path) -> Dict[str, List[str]]:
    merged: Dict[str, List[str]] = {"violations": [], "warnings": []}
    for path in sorted((Path(ep_dir) / "transcript").glob("*")):
        found = audit_text(path.read_text(encoding="utf-8", errors="replace"))
        for key in merged:
            merged[key] += [f"{path.name}: {item}" for item in found[key]]
    return merged
