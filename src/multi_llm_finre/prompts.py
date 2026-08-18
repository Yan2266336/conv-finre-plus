from __future__ import annotations

import json
from typing import Any, Dict, List


QUESTIONNAIRE_COLUMN_ALIASES = {
    "Annual Income": "[Income bracket] What is your annual income (incl. paycheck, RSU, estimated investments, etc.)?",
    "Income Liquidity": "[Income Liquidity] Which option best describes how you receive most of your income? (Can select multiple options if applicable)",
    "Total Assets": "[Total Assets] What is the approximate value of your total assets (before liabilities)?\n*Total assets include liquid assets, real estate, private investments, retirement accounts, business equity, and other holdings.",
    "Investment Experience": "[Investment Experience] How many years of investment experience do you have?",
    "Investment Goal": "[Investment Goal] What are your primary investment goals? (Can select multiple options if applicable)",
    "Prior Investment Experience": "[Prior Investment Experience] Do you have experience in investing in any of the following financial instruments? (Can select multiple options if applicable)",
    "Risk Attitude": "Which of the following statements most closely fits your attitude towards risk?",
    "Gender": "Please specify your gender.",
    "Age Group": "Which of the following age groups do you belong to?",
    "Occupation": "What is your current primary occupation or industry?",
    "Life Stage": "Which of the following best describes your current life stage and household responsibilities?",
    "Planned Expenditures": "Do you anticipate any significant financial expenditures within the next 12 months?",
    "Crash Reaction": "If your investment portfolio experienced a sudden and significant decline (e.g., -15% in a week), what would be your most likely immediate reaction?",
    "Social Influence": "To what extent do trending topics on social media (e.g., Reddit, Twitter) or peer discussions influence your investment decisions?",
    "Financial Literacy": "How would you rate your understanding of professional financial concepts and metrics (e.g., P/E ratio, Volatility, Sharpe Ratio)?",
    "State": "Which U.S. state do you currently reside in? (if not in the U.S., select “Not in the U.S.”)",
    "Emergency Fund": "Without selling long-term investments, how many months of living expenses could you cover with readily available cash or cash equivalents?",
    "Liabilities": "Do you currently have any of the following liabilities?",
}


def generate_detailed_onboarding_prompt(profile: Dict[str, Any]) -> str:
    survey_details = ""
    for alias, col_name in QUESTIONNAIRE_COLUMN_ALIASES.items():
        if col_name in profile:
            survey_details += f"Question: {col_name}\nAnswer: {profile[col_name]}\n\n"

    prompt = f"""
Act as a senior financial advisor and simulate a short onboarding interview.

CLIENT SURVEY RESPONSES:
{survey_details}

TASK:
Write exactly 4 lines, alternating advisor and user:
1. advisor opens and asks about life situation
2. user answers naturally
3. advisor asks about financial goals / risk / stability
4. user answers naturally

FORMAT RULES:
- Return plain text only
- Exactly 4 non-empty lines
- Prefix each line with either "advisor:" or "user:"
- No JSON
- No markdown fences
- Keep each line concise, usually 1 to 2 sentences
"""
    return prompt.strip()



def build_market_text(snapshot: Dict[str, Dict[str, Any]]) -> str:
    lines: List[str] = []
    for tk, v in snapshot.items():
        trend_str = f"{v['price_trend'][0]} -> {v['price_trend'][-1]}"
        lines.append(
            f"- {tk}: 7D Ret {v['7d_ret']}, variance {v['var']:.6f}, max drawdown {v['mdd']:.2%}, trend ({trend_str}), current price {v['current_price']}"
        )
    return "\n".join(lines)



def build_dna_insight(lambda_i: float, gamma_i: float) -> str:
    dna_insight: List[str] = []
    if lambda_i > 0.1:
        dna_insight.append("This investor dislikes price volatility.")
    if gamma_i > 0.1:
        dna_insight.append("This investor is highly averse to sharp peak-to-trough drawdowns.")
    if not dna_insight:
        dna_insight.append("This investor can tolerate moderate short-term noise when upside looks attractive.")
    return " ".join(dna_insight)



def advisor_system_prompt(advisor_kind: str) -> str:
    role_map = {
        "utility": (
            "You are the Rational Utility Advisor. "
            "You focus on long-term risk-adjusted decision quality."
        ),
        "momentum": (
            "You are the Market Momentum Advisor. "
            "You focus on recent return trends and short-term upside."
        ),
        "risk": (
            "You are the Risk Sensitivity Advisor. "
            "You focus on downside protection, volatility, and drawdown control."
        ),
    }

    extra_map = {
        "utility": (
            "Write exactly 1 short sentence, under 35 words. "
            "End with a complete sentence."
        ),
        "momentum": (
            "Write exactly 1 short sentence, under 35 words. "
            "Focus only on the strongest short-term upside. "
            "End with a complete sentence."
        ),
        "risk": (
            "Write exactly 1 short sentence, under 35 words. "
            "Focus only on preserving capital and limiting downside. "
            "End with a complete sentence."
        ),
    }

    return (
        role_map[advisor_kind]
        + " Never mention formulas, lambda/gamma, z-scores, hidden labels, or inverse optimization. "
        + "Translate quantitative evidence into natural financial advice. "
        + "You must explicitly mention exactly one recommended stock ticker in parentheses, for example (MRK). "
        + "Respond in plain text only. "
        + "Do not use JSON. "
        + "Do not use markdown fences. "
        + "Do not use bullet points. "
        + extra_map[advisor_kind]
    )



def advisor_user_prompt(
    advisor_kind: str,
    step_idx: int,
    history: List[Dict[str, Any]],
    snapshot: Dict[str, Dict[str, Any]],
    feedback: str,
    ranks: Dict[str, List[str]],
    lambda_i: float,
    gamma_i: float,
    recent_history_window: int,
) -> str:
    market_text = build_market_text(snapshot)
    insight_text = build_dna_insight(lambda_i, gamma_i)
    recent_history = json.dumps(history[-recent_history_window:], indent=2, ensure_ascii=False)
    top_pick = {
        "utility": ranks["utility"][0],
        "momentum": ranks["return"][0],
        "risk": ranks["volatility"][0],
    }[advisor_kind]
    focus_hint = {
        "utility": "Recommend the most balanced choice for this investor.",
        "momentum": "Recommend the strongest trend-following choice.",
        "risk": "Recommend the safest capital-preservation choice.",
    }[advisor_kind]

    return f"""
Step {step_idx}/23.

Market snapshot:
{market_text}

Recent history:
{recent_history}

Last-round feedback:
{feedback}

Internal guidance:
- User insight: {insight_text}
- Utility rank: {ranks['utility']}
- Momentum rank: {ranks['return']}
- Safety rank: {ranks['volatility']}

Task:
- {focus_hint}
- Your recommendation should generally align with {top_pick}.
- Speak directly to the investor in natural language.
- Return plain text only.
- Do not use JSON.
- Keep it concise, usually 1 or 2 sentences.
""".strip()



def user_system_prompt() -> str:
    return (
        "You are the investor in a longitudinal stock advisory conversation. "
        "You may agree or disagree with advisors. "
        "Your reasoning can be subjective, emotional, pragmatic, or inconsistent. "
        "Do not mention hidden formulas or hidden labels. "
        "Respond in plain text only, with no JSON and no markdown fences."
    )



def user_prompt(
    step_idx: int,
    history: List[Dict[str, Any]],
    snapshot: Dict[str, Dict[str, Any]],
    feedback: str,
    advisor_outputs: Dict[str, Dict[str, Any]],
    chosen_asset: str | None,
    enforce_ground_truth_choice: bool,
    recent_history_window: int,
) -> str:
    market_text = build_market_text(snapshot)
    recent_history = json.dumps(history[-recent_history_window:], indent=2, ensure_ascii=False)
    advisor_text = json.dumps(advisor_outputs, indent=2, ensure_ascii=False)
    choice_constraint = (
        f"Your final choice should be {chosen_asset}. Mention it naturally in your response."
        if enforce_ground_truth_choice and chosen_asset
        else "Choose the asset you prefer after hearing the advisors, and mention it naturally in your response."
    )

    return f"""
Step {step_idx}/23.

Market snapshot:
{market_text}

Recent history:
{recent_history}

Last-round feedback:
{feedback}

Advisor panel outputs:
{advisor_text}

Task:
- Respond as the investor.
- {choice_constraint}
- If you disagree with one or more advisors, make the reason sound natural and human.
- Return plain text only.
- Do not use JSON.
- Keep it concise, usually 1 or 2 sentences.
""".strip()
