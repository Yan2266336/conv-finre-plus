from pathlib import Path

import pytest

from conv_finre_plus.simulation.env import EnvError, MarketEnv, ticker_label
from conv_finre_plus.simulation.platform_data import N_STEPS, load_platform_market
from sim_fixtures import make_market


def test_labels():
    env = MarketEnv(make_market())
    assert ticker_label(0) == "Ticker 1"
    assert env.label("A2") == "Ticker 3"
    for text in ("Ticker 3", "ticker 3", "3", " Ticker3 "):
        assert env.asset_for(text) == "A2"


@pytest.mark.parametrize("bad", ["Tesla", "Ticker 11", "Ticker 0", ""])
def test_bad_ticker_rejected_without_advancing(bad):
    env = MarketEnv(make_market())
    with pytest.raises(EnvError):
        env.pick(bad, "reason")
    assert env.picks == [] and env.window_len == 7


def test_reason_required():
    env = MarketEnv(make_market())
    with pytest.raises(EnvError, match="reason"):
        env.pick("Ticker 1", "  ")


def test_pick_return_and_date():
    market = make_market()
    env = MarketEnv(market)
    message = env.pick("Ticker 2", "rising")
    t = 6
    expected = market.close("A1", t + 1) / market.close("A1", t) - 1
    assert env.picks[0]["ret"] == pytest.approx(expected)
    assert env.picks[0]["date"] == market.dates[t + 1]
    assert message.startswith("Pick 1: Ticker 2 → next-day return ")
    assert env.window_len == 8


def test_status_and_finish():
    env = MarketEnv(make_market())
    assert "complete" not in env.status()
    for _ in range(N_STEPS):
        env.pick("Ticker 1", "same")
    assert env.finished and "complete" in env.status()
    with pytest.raises(EnvError):
        env.pick("Ticker 1", "one more")


def test_chart_shows_only_visible_days_and_no_real_names():
    env = MarketEnv(make_market())
    text = env.chart()
    assert "Day 7" in text and "Day 8" not in text
    assert "A0" not in text and "Ticker 1" in text
    single = env.chart(ticker="2")
    assert "Ticker 2" in single and "Ticker 1 " not in single


def test_intraday_limits():
    env = MarketEnv(make_market())
    assert "Day 7" in env.intraday()
    assert "Day 3" in env.intraday(day=3)
    with pytest.raises(EnvError):
        env.intraday(day=8)
    with pytest.raises(EnvError):
        env.intraday(day=0)


def test_portfolio():
    env = MarketEnv(make_market())
    assert "No selections yet" in env.portfolio()
    env.pick("Ticker 1", "x")
    text = env.portfolio()
    assert "Ticker 1" in text and "Cumulative return" in text


def test_reset_then_resume_from_state():
    env = MarketEnv(make_market())
    env.pick("Ticker 1", "x")
    env.pick("Ticker 2", "y")
    env.reset()
    assert env.picks == [] and env.resets == 1 and env.window_len == 7
    env.pick("Ticker 3", "z")
    again = MarketEnv(make_market(), env.to_state())
    assert again.resets == 1 and len(again.picks) == 1
    traj = again.trajectory()
    assert [s["asset"] for s in traj["selections"]] == ["A2"]
    assert traj["selections"][0]["reason"] == "z"
    assert traj["resets"] == 1


MARKET = Path("data/market/multi_intradays_20251021.json")


@pytest.mark.skipif(not Path("data/trajectories").exists() or not MARKET.exists(),
                    reason="participant data is not on this machine")
def test_replaying_every_human_reproduces_their_returns():
    from conv_finre_plus.simulation.participants import load_participants

    market = load_platform_market(MARKET)
    people = load_participants(
        "data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx",
        "data/trajectories")
    checked = 0
    for person in people:
        env = MarketEnv(market)
        for sel in person.selections:
            env.pick(env.label(sel["asset"]), "replay")
            got = env.picks[-1]
            assert got["ret"] == pytest.approx(float(sel["ret"]), abs=1e-12)
            assert got["date"] == sel["date"]
            checked += 1
    assert checked == 966
