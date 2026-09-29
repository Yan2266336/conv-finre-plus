"""Language grounding of the simulators' reasons (spec §5, secondary).

Numbers are checked against what the platform showed at that step; whether a
reason fits the person is judged by a separate model on a fixed scale.
"""
from __future__ import annotations

import os
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from ..simulation.platform_data import START_DAY, PlatformMarket

_CLAIM = re.compile(r"Ticker\s*(\d{1,2})\b([^.;\n]{0,60}?)([+-]?\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
_NEGATIVE_WORDS = re.compile(r"\b(fell|fall|falls|dropped|drop|drops|down|declined|decline|lost|loss|slipped|sank)\b", re.IGNORECASE)
_POSITIVE_WORDS = re.compile(r"\b(rose|rise|rises|up|gained|gain|gains|increased|climbed|jumped|rallied)\b", re.IGNORECASE)


def extract_claims(reason: str) -> List[Tuple[int, float, bool]]:
    """Extract ticker, value, and sign_known from reason text.

    Returns (ticker_number, signed_percent, sign_known) where:
    - sign_known=True if sign is explicit or inferred from direction word
    - sign_known=False if only magnitude is stated
    """
    result = []
    for ticker_str, between_text, value_str in _CLAIM.findall(reason or ""):
        ticker = int(ticker_str)
        value = float(value_str)

        # Check if number has explicit sign
        has_explicit_sign = value_str[0] in ('+', '-')

        if has_explicit_sign:
            # Explicit sign always wins
            result.append((ticker, value, True))
        else:
            # value is positive (no sign), check for direction words
            neg_match = _NEGATIVE_WORDS.search(between_text)
            pos_match = _POSITIVE_WORDS.search(between_text)

            if neg_match:
                result.append((ticker, -abs(value), True))
            elif pos_match:
                result.append((ticker, abs(value), True))
            else:
                result.append((ticker, abs(value), False))

    return result


def candidate_values(market: PlatformMarket, asset: str, window_len: int) -> List[float]:
    """Percent changes a reader of the platform could have meant."""
    t = window_len - 1
    close = [market.close(asset, d) for d in range(window_len)]
    values = [(close[t] / close[0] - 1) * 100]
    for back in range(1, min(7, t) + 1):
        values.append((close[t] / close[t - back] - 1) * 100)
    bars = market.bars[asset][t]
    values.append((bars[-1] / bars[0] - 1) * 100)
    return values


def claim_supported(value: float, candidates: Sequence[float], sign_known: bool = True,
                    tol_pp: float = 0.3, tol_rel: float = 0.1) -> bool:
    """Check if a claimed value is supported by candidates.

    If sign_known, compare value directly to candidates.
    If not sign_known, compare absolute values (direction is uncertain).
    """
    if sign_known:
        # Compare signed value directly
        for c in candidates:
            if abs(value - c) <= max(tol_pp, tol_rel * abs(c)):
                return True
    else:
        # Compare magnitudes only (direction uncertain)
        for c in candidates:
            if abs(abs(value) - abs(c)) <= max(tol_pp, tol_rel * abs(c)):
                return True
    return False


def numeric_grounding(market: PlatformMarket, runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in runs[runs["status"] == "complete"].itertuples():
        n = ok = 0
        for step, reason in enumerate(r.reasons, start=1):
            window_len = START_DAY + step - 1
            for k, value, sign_known in extract_claims(reason):
                if not 1 <= k <= len(market.assets):
                    n += 1
                    continue
                n += 1
                ok += claim_supported(value, candidate_values(market, market.assets[k - 1], window_len),
                                     sign_known=sign_known)
        rows.append({"harness": r.harness, "user_id": r.user_id, "run_idx": r.run_idx,
                     "n_claims": n, "n_supported": ok,
                     "unsupported_rate": (n - ok) / n if n else float("nan")})
    return pd.DataFrame(rows)


JUDGE_PROMPT = """\
You are assessing whether an investor's stated reasons fit who they are.

Investor profile (their own questionnaire answers):
{persona}

The reasons this investor gave for each of their stock choices, in order:
{reasons}

On a scale of 1 to 5, how consistent are these reasons with the profile?
1 = clearly contradicts the profile (e.g. a very cautious person chasing the
most volatile stock), 3 = neither consistent nor inconsistent, 5 = clearly
consistent throughout. Think briefly, then end with a line "SCORE: <1-5>".
"""


def parse_score(text: str) -> Optional[int]:
    match = re.search(r"SCORE:\s*([1-5])(?![\d.])", text or "")
    return int(match.group(1)) if match else None


def judge_profile_consistency(persona_text: str, reasons: Sequence[str],
                              complete: Callable[[str], str]) -> Optional[int]:
    listing = "\n".join(f"{i}. {r}" for i, r in enumerate(reasons, start=1))
    return parse_score(complete(JUDGE_PROMPT.format(persona=persona_text, reasons=listing)))


def deepseek_complete(model: str = "deepseek-v4-flash") -> Callable[[str], str]:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

    def complete(prompt: str) -> str:
        reply = client.chat.completions.create(
            model=model, temperature=0, messages=[{"role": "user", "content": prompt}])
        return reply.choices[0].message.content or ""
    return complete


def profile_consistency(runs: pd.DataFrame, personas: Dict[str, str],
                        complete: Callable[[str], str]) -> pd.DataFrame:
    rows = []
    for r in runs[runs["status"] == "complete"].itertuples():
        if r.user_id not in personas:
            continue
        rows.append({"harness": r.harness, "user_id": r.user_id, "run_idx": r.run_idx,
                     "profile_consistency": judge_profile_consistency(
                         personas[r.user_id], r.reasons, complete)})
    return pd.DataFrame(rows)
