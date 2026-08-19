"""Questionnaire parsing and ordinal risk encoding (spec §9-R1)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

RISK_ITEMS: Tuple[str, ...] = (
    "risk_attitude",
    "crash_reaction",
    "emergency_fund",
    "financial_literacy",
    "investment_experience",
)

COLUMN_ALIASES: Dict[str, str] = {
    "risk_attitude": (
        "Which of the following statements most closely fits your attitude towards risk?"
    ),
    "crash_reaction": (
        "If your investment portfolio experienced a sudden and significant decline "
        "(e.g., -15% in a week), what would be your most likely immediate reaction?"
    ),
    "emergency_fund": (
        "Without selling long-term investments, how many months of living expenses "
        "could you cover with readily available cash or cash equivalents?"
    ),
    "financial_literacy": (
        "How would you rate your understanding of professional financial concepts "
        "and metrics (e.g., P/E ratio, Volatility, Sharpe Ratio)?"
    ),
    "investment_experience": (
        "[Investment Experience] How many years of investment experience do you have?"
    ),
}

# Ordered low -> high risk tolerance / capacity / knowledge.
# Matching is substring matching on dash-normalised lowercase text; first hit wins,
# so no earlier keyword may be a substring of a later option's text.
_ORDINAL_KEYWORDS: Dict[str, List[str]] = {
    "risk_attitude": [
        "very risk averse",
        "minimal gain",
        "preserve our capital",
        "fairly cautious",
    ],
    "crash_reaction": [
        "sell immediately",
        "significant anxiety",
        "stay calm",
        "buying opportunity",
    ],
    "emergency_fund": [
        "less than 1",
        # The 42-participant survey offers a coarser "Less than 3 months"
        # option that the 10-participant pilot did not; it spans the
        # "less than 1" and "1-3" bands, so it sits with the latter.
        "less than 3",
        "1-3 month",
        "3-6 month",
        "6-12 month",
        "more than 12",
    ],
    "financial_literacy": [
        "no understanding",
        "beginner",
        "intermediate",
        "advanced",
        "expert",
    ],
    "investment_experience": [
        "no prior investment experience",
        "less than 1 year",
        "1-3 year",
        "3-5 year",
        "5-10 year",
        "more than 10",
    ],
}


def normalize_name(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _normalize_answer(value: Any) -> str:
    """Lowercase and fold en/em dashes so '3–6 months' matches '3-6 month'."""
    text = str(value).strip().lower()
    return text.replace("–", "-").replace("—", "-").replace("−", "-")


def load_questionnaire(path: str | Path) -> pd.DataFrame:
    return pd.read_excel(path)


def profile_dict(row: pd.Series) -> Dict[str, Any]:
    return {str(k): v for k, v in row.to_dict().items()}


def _ordinal_score(raw: Any, keywords: List[str]) -> float | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = _normalize_answer(raw)
    if not text or text == "nan":
        return None
    for idx, kw in enumerate(keywords):
        if kw in text:
            return idx / (len(keywords) - 1)
    return None


def encode_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map the five risk items onto [0, 1]. Unmatched answers fall back to the
    column median and are recorded in ``result.attrs['unmatched']``."""
    unmatched: List[Tuple[Any, str, Any]] = []
    columns: Dict[str, pd.Series] = {}

    for item in RISK_ITEMS:
        col = COLUMN_ALIASES[item]
        keywords = _ORDINAL_KEYWORDS[item]
        if col not in df.columns:
            columns[item] = pd.Series(0.5, index=df.index, dtype=float)
            continue
        scores: List[float | None] = []
        for idx, raw in df[col].items():
            score = _ordinal_score(raw, keywords)
            if score is None:
                unmatched.append((idx, item, raw))
            scores.append(score)
        series = pd.Series(scores, index=df.index, dtype="float64")
        fill = series.median()
        columns[item] = series.fillna(0.5 if pd.isna(fill) else fill)

    out = pd.DataFrame(columns, index=df.index)[list(RISK_ITEMS)]
    out.attrs["unmatched"] = unmatched
    return out
