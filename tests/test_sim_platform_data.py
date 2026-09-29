import json
from pathlib import Path

import pytest

from conv_finre_plus.simulation.participants import load_participants, persona_from_row
from conv_finre_plus.simulation.platform_data import (
    N_DAYS, N_STEPS, START_DAY, load_platform_market)

MARKET = Path("data/market/multi_intradays_20251021.json")
QUESTIONNAIRE = Path("data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx")
TRAJECTORIES = Path("data/trajectories")
needs_data = pytest.mark.skipif(
    not (MARKET.exists() and QUESTIONNAIRE.exists() and TRAJECTORIES.exists()),
    reason="participant data is not on this machine")


def test_constants():
    assert (START_DAY, N_DAYS, N_STEPS) == (7, 30, 23)


def test_load_rejects_misaligned_dates(tmp_path):
    raw = {"A": [{"date": f"d{i}", "close": [1.0]} for i in range(N_DAYS)],
           "B": [{"date": f"x{i}", "close": [1.0]} for i in range(N_DAYS)]}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="dates"):
        load_platform_market(path)


def test_load_rejects_wrong_length(tmp_path):
    raw = {"A": [{"date": f"d{i}", "close": [1.0]} for i in range(5)]}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="30"):
        load_platform_market(path)


@needs_data
def test_real_market_order_and_close():
    market = load_platform_market(MARKET)
    assert market.assets == ["AMZN", "JPM", "LIN", "MMM", "MRK",
                             "PG", "SPG", "TSLA", "VZ", "XOM"]
    assert len(market.dates) == N_DAYS
    assert market.close("AMZN", 0) == market.bars["AMZN"][0][-1]


def test_persona_drops_identifying_and_empty_fields():
    row = {"Timestamp": "2026-01-01", "Name": "Ada Placeholder",
           "Which age group?": "25-34", "Column 8": float("nan"),
           "After completing the stock selection exercise, a summary file will "
           "be downloaded automatically. Please upload that file here to proceed.":
               "https://drive.example/file",
           "Consent question:\nI have read the information above": "Yes",
           "Risk   attitude?": "  fairly cautious  "}
    persona = persona_from_row(row)
    assert persona == [("Which age group?", "25-34"),
                       ("Risk attitude?", "fairly cautious")]


@needs_data
def test_real_participants():
    from conv_finre_plus.common.pseudonyms import read_map_names

    people = load_participants(QUESTIONNAIRE, TRAJECTORIES)
    assert len(people) == 42
    assert all(p.user_id.startswith("User_") for p in people)
    assert all(len(p.selections) == N_STEPS for p in people)
    names = read_map_names("data/questionnaires/pseudonym_map.json")
    for p in people:
        text = " ".join(f"{q} {a}" for q, a in p.persona)
        assert not any(n and n in text for n in names)
