"""Saying, in English, what a condition measures.

A directory called `conv-finre-plus__hist-wrong_user` is a name, not an
explanation, and by the time anyone reads the results they will not have the
condition matrix in mind. Every result carries this text.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

HISTORY = {
    "full": "the whole conversation -- onboarding and every completed round of "
            "investor and panel. The baseline every other condition is read "
            "against",
    "market_only": "no conversation at all, only the market snapshot. The "
                   "floor: whatever is scored here came from the market alone, "
                   "knowing nothing about the person",
    "onboarding_only": "the opening profile exchange only -- goals, "
                       "constraints, stated risk attitude -- and no decision "
                       "rounds. What self-report is worth before any behaviour "
                       "has been observed",
    "wrong_user": "the participant's own onboarding, then another "
                  "participant's decision rounds. The same quantity of history, "
                  "none of it theirs: a model scoring as well here as on "
                  "`full` was reading a history, not this one",
    "recent_3": "onboarding plus the last three completed rounds. How much "
                "history is enough",
    "recent_5": "onboarding plus the last five completed rounds. How much "
                "history is enough",
    "shuffled": "every round of the full history in a scrambled order. Whether "
                "the model uses the sequence or just the bag of rounds",
    "contradictory": "only the three rounds where the participant's own choice "
                     "sat lowest in their fitted utility ranking -- their most "
                     "self-inconsistent decisions",
}

PREF_PROTOCOL = {
    "informed_prior": "fitted from the choices made before this step, shrunk "
                      "toward a prior taken from the other participants",
    "prefix_only": "fitted only on this participant's own earlier choices, with "
                   "no prior -- strictly causal, and noisy early",
    "oracle": "fitted on the whole trajectory including later steps. Not "
              "causal; an upper bound on what any estimate could recover",
    "questionnaire_only": "no choices used at all, only the self-reported "
                          "prior. The floor for preference estimation",
}

SIGN = {
    "free": "risk aversions free to go negative",
    "constrained": "risk aversions confined to non-negative, so risk-seeking "
                   "cannot be represented",
}

UTILITY_MODEL = {
    "primary": "utility is gain minus variance and max-drawdown terms",
    "vol": "volatility in place of variance -- a robustness check on the risk "
           "term",
    "cvar_semivar": "semivariance and worst-day loss in place of variance and "
                    "max drawdown: downside risk rather than symmetric risk",
    "questionnaire_ordinal": "no inverse optimization at all; the questionnaire "
                             "risk score blends return against risk directly",
}

ARCH = {
    "multi_agent": "multi-agent conversations (six roles across three vendors)",
    "single_agent": "single-agent conversations (one model, one call)",
}


def experiment_summary(condition: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """What this condition shows the model, and what the answer is scored on."""
    if not condition:
        return {"summary": "the condition was not recorded with the data"}
    history = str(condition.get("history", ""))
    return {
        "summary": (
            f"Prompt: {HISTORY.get(history, history)}. "
            f"Labels: preferences {PREF_PROTOCOL.get(str(condition.get('pref_protocol')), '?')}, "
            f"{SIGN.get(str(condition.get('sign')), '?')}; "
            f"{UTILITY_MODEL.get(str(condition.get('utility_model')), '?')}. "
            f"Built from {ARCH.get(str(condition.get('gen_arch')), '?')}."
        ),
        "prompt_contains": HISTORY.get(history, history),
        "preferences": PREF_PROTOCOL.get(str(condition.get("pref_protocol")), ""),
        "sign": SIGN.get(str(condition.get("sign")), ""),
        "utility": UTILITY_MODEL.get(str(condition.get("utility_model")), ""),
        "conversations": ARCH.get(str(condition.get("gen_arch")), ""),
    }
