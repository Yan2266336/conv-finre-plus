"""Five functional roles of the multi-agent synthesis pipeline (spec §5.2)."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from .evidence import EvidenceBundle

ROLE_NAMES = (
    "profile_interpreter",
    "market_narrator",
    "advisors",
    "user_realizer",
    "consistency_critic",
    "coordinator",
)

# Terms that must never reach user-facing text. The generative roles are told
# to avoid them; the critic is given the same list so it can detect them.
FORBIDDEN_TERMS = (
    "utility function",
    "lambda",
    "gamma",
    "z-score",
    "inverse optimization",
    "utility rank",
    "momentum rank",
    "safety rank",
    "ground truth",
)

_NO_LEAK = (
    "Never mention any of these: " + ", ".join(FORBIDDEN_TERMS) + ". "
    "Never reveal any hidden benchmark label. "
)

# Roles that emit text a reader will see. The critic and coordinator only emit
# JSON verdicts, so they are held to a different contract.
GENERATIVE_ROLES = (
    "profile_interpreter",
    "market_narrator",
    "advisors",
    "user_realizer",
)

# Shared by both arms. The single-agent prompt used to carry its own copy of
# this, which is how the two briefs drifted apart: an instruction added to one
# arm and missing from the other is not an architectural difference, but the
# paired comparison cannot tell the two apart.
ADVISOR_PICK_RULE = (
    "'your_pick' gives each advisor the asset at the head of its own ranking. "
    "Argue for that asset and no other -- you are the voice of that ranking, "
    "not a fourth opinion. Name it in the opening clause and recommend it "
    "there; never open by granting the case for a rival ('While X is safer, "
    "Y...'), because a line that leads with a concession reads as a vote for "
    "whatever follows it. Say why the figures in the snapshot support your "
    "pick, and you may add what you are giving up by passing over a rival, but "
    "the recommendation stays the one you were given even when another name "
    "looks better to you. Each advisor names exactly one asset, by COMPANY "
    "NAME rather than ticker symbol -- this is spoken advice, not a trading "
    "terminal. Three people talking to a client do not open the same way: no "
    "two advisors may begin with the same construction, and none may use a "
    "stock formula such as 'X is my recommendation'. "
)

_SYSTEM_PROMPTS: Dict[str, str] = {
    "profile_interpreter": (
        "You convert structured questionnaire fields into bounded persona cues "
        "and constraints for a financial advisory simulation. "
        "Do not invent demographics, goals, or financial facts that are absent "
        "from the fields you are given. " + _NO_LEAK +
        "Return plain text only, at most 6 short sentences."
    ),
    "market_narrator": (
        "You turn observed market numbers into faithful natural language. "
        "You may only describe the figures you are given. Never use future "
        "prices, and never speculate about prices beyond the current step. "
        + _NO_LEAK +
        "Return plain text only, 2 to 4 sentences."
    ),
    "advisors": (
        "You simulate a panel of three financial advisors for one decision step. "
        "Advisor 1 (Rational Utility) argues for the most balanced risk-adjusted "
        "choice for this investor. Advisor 2 (Market Momentum) argues for the "
        "strongest recent trend. Advisor 3 (Risk Sensitivity) argues for capital "
        "preservation and for that alone: it weighs volatility and drawdown, "
        "never expected return and never how well an asset suits the "
        "investor's goals. Trading its own pick away for a higher return is "
        "Advisor 1's job, not its own. " + _NO_LEAK +
        "Translate quantitative evidence into natural financial advice. "
        + ADVISOR_PICK_RULE +

        "Return exactly three lines, prefixed 'utility:', 'momentum:', 'risk:'. "
        "Plain text only, no JSON, no markdown fences."
    ),
    "user_realizer": (
        "You are the investor in a longitudinal advisory conversation. "
        "Speak in the first person as the client, about your own money. You are "
        "not the advisor: never address the reader as 'you', never give advice, "
        "and never caution anyone about their risk tolerance. "
        "'advice_this_step' is what the three advisors have just said to you. "
        "Answer it the way a person answers advice in the room -- take one up, "
        "brush one aside, or say why none of it changes your mind. Do not "
        "summarise all three in turn, and do not quote their figures back. "
        "Your reasoning can be subjective, emotional, pragmatic, or inconsistent. "
        "You must stay consistent with your recorded behaviour and profile. "
        "Vary your wording between steps; do not reuse the same sentence frame. "
        + _NO_LEAK +
        "Return plain text only, 1 to 2 sentences."
    ),
    "consistency_critic": (
        "You audit a draft advisory turn against its source evidence. "
        "Check factual grounding against the market snapshot, temporal order, "
        "role consistency, whether the recorded action was altered, and whether "
        "any hidden benchmark variable leaked. Do not introduce new content. "
        "Report only what is actually wrong. Most drafts are fine, and an "
        "empty violations list is the normal answer; do not look for a fault "
        "in order to have something to say. Naming the recorded choice once in "
        "plain prose is a commitment even when the draft also explains what it "
        "is turning down. "
        "Flag a leak if the draft mentions any of these: "
        + ", ".join(FORBIDDEN_TERMS) + ". "
        'Return a JSON object exactly like {"ok": true, "violations": []}. '
        "No markdown fences."
    ),
    "coordinator": (
        "You decide whether a drafted advisory turn is acceptable given the "
        "critic's findings. You must never override the gold structured evidence. "
        'Return a JSON object exactly like {"accept": true, "reason": "..."}. '
        "No markdown fences."
    ),
}

# The decision instruction differs by mode and is load-bearing. In realization
# the choice already happened and the model's only job is to voice it; without
# saying so the model hedges ("I'll weigh these options") and names whatever
# ticker the advisors pushed, leaving the text contradicting the label.
REALIZATION_DECISION = (
    "The investor has ALREADY made this decision. Your job is only to voice it. "
    "The user line MUST commit to the asset given as 'recorded_choice' -- name "
    "it by COMPANY NAME, the way people actually talk about stocks, exactly "
    "once and in plain prose, and treat it as settled rather than as something "
    "still under consideration. Never write its ticker symbol. "
    "Do not hedge, do not defer, do not say you will "
    "think about it. Do not repeat the name in parentheses; that formatting "
    "belongs to the advisors, not to the investor. If the choice differs from "
    "what the advisors recommended, give a short human reason for overriding "
    "them. "
    "This is a reply in a conversation, not a statement of your reasons. Name "
    "at least one asset an advisor just argued for and say what you are doing "
    "with that advice -- taking it, turning it down, or holding it against the "
    "one you are keeping. A turn that only explains your own choice, as though "
    "no one had spoken, does not answer anybody. "
    "Write the way this particular person would in the moment -- their history "
    "is in the evidence, so react to what just happened rather than restating a "
    "standing rationale. Never open with the same words as your previous turns; "
    "in particular do not begin every turn with 'I've decided to go with'. "
)

SIMULATION_DECISION = (
    "Decide which single stock to buy this step, as this person would decide "
    "given their profile and their own past choices -- not as an optimal agent "
    "would. The user line MUST commit to exactly one asset, referred to by "
    "company name rather than ticker symbol. "
)


def decision_instruction(mode: str) -> str:
    if mode == "realization":
        return REALIZATION_DECISION
    if mode == "simulation":
        return SIMULATION_DECISION
    raise ValueError(
        f"unknown mode {mode!r}; expected 'realization' or 'simulation'")


ONBOARDING_SYSTEM = (
    "Simulate a four-line onboarding interview between a financial advisor and "
    "a client, alternating 'advisor:' and 'user:'. Ground every client answer in "
    "the questionnaire fields you are given, and invent nothing else. "
    + _NO_LEAK +
    "Plain text only, exactly four lines, each prefixed 'advisor:' or 'user:'."
)


def system_prompt(role: str) -> str:
    if role not in _SYSTEM_PROMPTS:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLE_NAMES}")
    return _SYSTEM_PROMPTS[role]


def render_user_prompt(bundle: EvidenceBundle) -> str:
    return json.dumps(bundle.payload, indent=2, ensure_ascii=False, default=str)


def strip_fences(text: Optional[str]) -> str:
    if not text:
        return ""
    out = text.strip()
    out = re.sub(r"^```(?:json|text)?\s*", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*```$", "", out)
    return out.strip()


def extract_ticker(text: str, candidates: List[str]) -> Optional[str]:
    """The asset the text commits to, given by symbol OR company name.

    Dialogue says "Amazon", not "AMZN". Matching symbols only would return None
    for every such turn, and in simulation mode that silently becomes "no
    choice" and falls back to the top of the ranking.
    """
    from ..common.tickers import resolve_asset

    return resolve_asset(strip_fences(text), candidates)


def parse_advisor_panel(text: str, candidates: List[str]) -> Dict[str, Dict[str, str]]:
    body = strip_fences(text)
    wanted = {
        "utility": "utility_advisor",
        "momentum": "momentum_advisor",
        "risk": "safety_advisor",
    }
    found: Dict[str, Dict[str, str]] = {}
    for line in body.splitlines():
        match = re.match(r"^\s*(utility|momentum|risk)\s*:\s*(.+)$", line, re.IGNORECASE)
        if match:
            key = wanted[match.group(1).lower()]
            found.setdefault(key, {"msg": match.group(2).strip()})
    missing = set(wanted.values()) - set(found)
    if missing:
        raise ValueError(
            f"missing advisor section(s): {sorted(missing)} in output:\n{body[:500]}"
        )
    return found


def parse_user_turn(text: str, candidates: List[str]) -> Dict[str, str]:
    body = strip_fences(text)
    if not body:
        raise ValueError("user turn was empty")
    return {"msg": body, "choice": extract_ticker(body, candidates) or ""}


def _violation_strings(value: Any) -> List[str]:
    """Flatten whatever shape a critic used into a list of strings.

    Six roles run on four vendors here, and they do not agree on how to write
    a list of problems: some give strings, some give [code, explanation] pairs,
    some give objects. The schema stores strings, so normalise rather than let
    one vendor's habit fail the run.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [" ".join(f"{k}={v}" for k, v in value.items())]
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for item in value:
            if isinstance(item, (list, tuple)):
                out.append(": ".join(str(x) for x in item))
            elif isinstance(item, dict):
                out.extend(_violation_strings(item))
            elif str(item).strip():
                out.append(str(item))
        return out
    return [str(value)]


def parse_critique(text: str) -> Dict[str, Any]:
    body = strip_fences(text)
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return {"ok": False, "violations": [f"critic output was not JSON: {body[:200]}"]}
    if not isinstance(obj, dict) or "ok" not in obj:
        return {"ok": False, "violations": [f"critic output missing 'ok': {body[:200]}"]}
    return {"ok": bool(obj["ok"]),
            "violations": _violation_strings(obj.get("violations"))}


def parse_coordinator(text: str) -> Dict[str, Any]:
    body = strip_fences(text)
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return {"accept": False,
                "reason": f"coordinator output was not JSON: {body[:200]}"}
    if not isinstance(obj, dict) or "accept" not in obj:
        return {"accept": False,
                "reason": f"coordinator output missing 'accept': {body[:200]}"}
    return {"accept": bool(obj["accept"]), "reason": str(obj.get("reason", ""))}


def parse_onboarding(text: str) -> List[Dict[str, str]]:
    body = strip_fences(text)
    turns: List[Dict[str, str]] = []
    role: Optional[str] = None
    buffer: List[str] = []

    def flush() -> None:
        if role and buffer:
            turns.append({"role": role, "content": " ".join(buffer).strip()})

    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = re.match(r"^(advisor|user)\s*:\s*(.*)$", line, re.IGNORECASE)
        if match:
            flush()
            role = match.group(1).lower()
            buffer = [match.group(2).strip()] if match.group(2).strip() else []
        elif role:
            buffer.append(line)
    flush()

    if not turns:
        raise ValueError(f"could not parse onboarding from:\n{body[:500]}")
    return turns


def retry_note(reasons: Sequence[str]) -> str:
    """What to add to a prompt when its previous answer was rejected.

    Resampling blind leaves the model no reason to answer differently, and it
    mostly does not: the same phrasing comes back attempt after attempt. The
    rejection is information the model never sees unless it is handed back.
    """
    if not reasons:
        return ""
    return (
        "\n\nYour previous attempt was rejected: "
        + "; ".join(reasons)
        + ". Write it again, naming and recommending the asset you were given "
        "in the opening clause of that line. Do not begin with a rival."
    )


def advisors_off_pick(
    parsed: Dict[str, Dict[str, str]],
    references: "ReferenceViews",
    candidates: Sequence[str],
) -> List[str]:
    """Advisors whose prose argues for something other than their ranking head.

    Each advisor is the voice of one reference view, so text and ranking
    disagreeing means the panel misrepresents the view it stands for.
    """
    from ..common.tickers import advocated_asset, company_name

    heads = {
        "utility_advisor": references.utility_rank[0],
        "momentum_advisor": references.momentum_rank[0],
        "safety_advisor": references.safety_rank[0],
    }
    off = []
    for role, head in heads.items():
        said = advocated_asset(parsed[role]["msg"], candidates)
        if said != head:
            off.append(f"{role} argued for {company_name(said) if said else 'nothing'} "
                       f"but its ranking heads with {company_name(head)}")
    return off
