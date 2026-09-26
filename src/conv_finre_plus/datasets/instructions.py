"""The current-step instruction appended to every evaluation record.

The wording reproduces the two published variants so that new datasets stay
comparable with `evaluation/conv_finre_eval*.jsonl`.
"""
from __future__ import annotations

from typing import Dict, List

from ..common.schemas import SnapshotEntry
from .render import format_market_snapshot

_ONBOARDING_ONLY_MODES = {"onboarding_only"}
_NO_HISTORY_MODES = {"market_only", "onboarding_only"}

_FULL_TASK = """You are a personalized investment advisor.

Task:
Based on the FULL conversation above, which includes interactions between
the user and multiple advisors offering different investment perspectives,
infer the user's latent risk preference from their stated goals, emotional
reactions, and responses to these perspectives.

Then, using the current 7-day market snapshot, produce a personalized ranked
list of ALL candidate stocks from best to worst for this user.

Important:
- The conversation may include advisory viewpoints reflecting different
  principles (e.g., return-seeking, risk-averse, or balanced strategies).
- These viewpoints may be complementary or conflicting.
- Your goal is NOT to follow any advisor directly, but to infer which types
  of advice best align with THIS user's preferences as revealed through
  the conversation.
- The user's risk preference is NOT given explicitly and must be inferred
  from the conversation history."""

_NO_HISTORY_TASK = """You are a personalized investment advisor.

Task:
Based ONLY on the onboarding conversation above (user profile, goals, constraints, and risk attitude),
and the current 7-day market snapshot, produce a personalized ranked list of ALL candidate stocks
from best to worst for this user.

Important:
- Do NOT assume you have access to any post-onboarding interaction history.
- Use only the onboarding information to infer the user's preferences."""


_MARKET_ONLY_TASK = """You are a personalized investment advisor.

Task:
You have NOT been given any conversation with this user -- no onboarding, no
prior decisions, nothing about them at all. Using only the current 7-day market
snapshot, produce a ranked list of ALL candidate stocks from best to worst.

Important:
- Do NOT invent a user profile or claim to know this user's preferences.
- Rank on the market data alone."""


def build_step_instruction(
    snapshot: Dict[str, SnapshotEntry],
    tickers: List[str],
    step: int,
    date: str,
    history_mode: str,
    profile: str | None = None,
) -> Dict[str, str]:
    no_history = history_mode in _NO_HISTORY_MODES
    # market_only and onboarding_only used to share one wording, written for
    # onboarding_only: "Based ONLY on the onboarding conversation above". In
    # market_only there is no onboarding above and no conversation of any kind,
    # so the instruction asked for something the prompt did not supply -- and
    # seven of the nine worst parse rates in the benchmark landed on those two
    # conditions.
    if history_mode in _ONBOARDING_ONLY_MODES:
        task = _NO_HISTORY_TASK
    elif no_history:
        task = _MARKET_ONLY_TASK
    else:
        task = _FULL_TASK
    header = (
        f"Current market snapshot (7-day window) at step {step}"
        + (f" on {date}" if date else "")
        + ":"
        if no_history
        else "Current market snapshot (7-day window):"
    )

    # Only the profile interventions carry a structured profile; everything
    # else renders exactly as before, so existing datasets rebuild byte for byte.
    profile_section = f"{profile}\n\n" if profile else ""
    content = f"""
{task}

{profile_section}Candidates (must include all, exactly once):
{tickers}

{header}
{format_market_snapshot(snapshot, tickers)}

Output format (STRICT):
Return a VALID JSON object with exactly ONE key:
- "final_rank": a list of tickers ordered from best to worst.

Format example (for structure only, NOT actual output):
{{
  "final_rank": ["TICKER_1", "TICKER_2",..., "TICKER_{len(tickers)}"]
}}

Constraints:
- "final_rank" MUST be a permutation of the candidate list above.
- The list length MUST be exactly {len(tickers)}.
- No duplicate tickers.
- No missing tickers.
- Do NOT include any other keys.
- Do NOT include explanations or text outside the JSON.
- Do NOT use markdown or code fences.
"""
    return {"role": "user", "content": content}
