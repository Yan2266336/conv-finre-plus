from conv_finre_plus.simulation.task_prompt import FORBIDDEN_OBJECTIVE_WORDS, render_task

PERSONA = [("Which of the following age groups do you belong to?", "25-34"),
           ("Which of the following statements most closely fits your attitude towards risk?",
            "I am fairly cautious but willing to take some risk")]
# Short symbols (LIN, PG, VZ) are left out: they occur inside ordinary words.
REAL = ("AMZN", "JPM", "MMM", "MRK", "SPG", "TSLA", "XOM",
        "Amazon", "JPMorgan", "Linde", "Merck", "Procter", "Tesla", "Verizon", "Exxon")


def test_persona_and_original_rules_present():
    text = render_task(PERSONA)
    for q, a in PERSONA:
        assert f"- {q}: {a}" in text
    for phrase in ("Ticker 1", "Day 7/30", "Day 8", "re-decide which stock to buy",
                   "cfp-market pick", "cfp-market reset", "cfp-market intraday",
                   "cfp-market portfolio", "23"):
        assert phrase in text


def test_no_objective_and_no_real_identities():
    text = render_task(PERSONA).lower()
    assert not any(word in text for word in FORBIDDEN_OBJECTIVE_WORDS)
    assert not any(name.lower() in text for name in REAL)
