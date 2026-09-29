import json
import sys
from pathlib import Path

import pytest

from conv_finre_plus.simulation.episode import EpisodeSpec, RateLimited, run_episode
from conv_finre_plus.simulation.harness import HarnessAdapter
from conv_finre_plus.simulation.participants import Participant
from sim_fixtures import make_market

FAKE = str(Path(__file__).parent / "fake_agent.py")
PERSON = Participant(user_id="User_0", persona=[("Age?", "25-34")], selections=[])


def adapter(resume=True):
    return HarnessAdapter(
        name="fake", first=[sys.executable, FAKE, "{prompt}", "{session_id}"],
        resume=[sys.executable, FAKE, "{prompt}", "{session_id}"] if resume else None,
        session="preassign", timeout_seconds=60)


def run(tmp_path, **kw):
    spec = EpisodeSpec("fake", "User_0", 0)
    return spec, run_episode(spec, kw.pop("adapter", adapter()), PERSON, make_market(),
                             tmp_path, **kw)


def test_complete_in_one_call(tmp_path):
    spec, meta = run(tmp_path, harness_info={"version": "1.0"})
    ep = spec.dir(tmp_path)
    assert meta["status"] == "complete" and len(meta["calls"]) == 1
    traj = json.loads((ep / "trajectory.json").read_text())
    assert len(traj["selections"]) == 23 and traj["selections"][0]["reason"] == "it rose"
    assert (ep / "workspace" / "TASK.md").read_text().startswith("# Stock selection exercise")
    assert (ep / "transcript" / "call_0.stdout").exists()
    assert meta["harness_info"] == {"version": "1.0"} and meta["session_id"]
    # a finished episode is not run again
    assert run_episode(spec, adapter(), PERSON, make_market(), tmp_path)["calls"] == meta["calls"]
    assert meta["audit"] == {"violations": [], "warnings": []}


def test_first_prompt_carries_the_task():
    from conv_finre_plus.simulation.episode import CONTINUE_PROMPT, first_prompt

    task = "# Stock selection exercise\n..."
    assert first_prompt(task, resumed=False).startswith(task)
    assert "cfp-market portfolio" in first_prompt(task, resumed=True)
    assert CONTINUE_PROMPT.startswith("Please continue")


def test_resumes_until_done(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "10")
    _, meta = run(tmp_path)
    assert meta["status"] == "complete"
    assert [c["kind"] for c in meta["calls"]] == ["first", "resume", "resume"]


def test_fresh_session_when_harness_cannot_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "12")
    _, meta = run(tmp_path, adapter=adapter(resume=False))
    assert meta["status"] == "complete"
    assert [c["kind"] for c in meta["calls"]] == ["first", "fresh"]


def test_fails_after_max_continuations(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "1")
    spec, meta = run(tmp_path, max_continuations=3)
    assert meta["status"] == "failed" and len(meta["calls"]) == 4
    assert not (spec.dir(tmp_path) / "trajectory.json").exists()


def test_reset_is_counted_and_trajectory_is_last_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "reset_then_quit")
    spec, meta = run(tmp_path)
    assert meta["status"] == "complete" and meta["resets"] == 1
    traj = json.loads((spec.dir(tmp_path) / "trajectory.json").read_text())
    assert {s["reason"] for s in traj["selections"]} == {"it rose"}


def test_rate_limit_raises_and_does_not_count(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "rate_limit_once")
    monkeypatch.setenv("FAKE_MARKER", str(tmp_path / "fired"))
    spec = EpisodeSpec("fake", "User_0", 0)
    with pytest.raises(RateLimited):
        run_episode(spec, adapter(), PERSON, make_market(), tmp_path)
    meta = run_episode(spec, adapter(), PERSON, make_market(), tmp_path)
    assert meta["status"] == "complete"
    assert [c.get("rate_limited", False) for c in meta["calls"]] == [True, False]


def test_fresh_session_id_after_rate_limit(tmp_path, monkeypatch):
    """Controller ruling R2: a preassigned session id that was rate-limited before
    it was ever established must not be reused for the next first/fresh call —
    a real harness may reject reusing an id it already registered."""
    monkeypatch.setenv("FAKE_MODE", "rate_limit_once")
    monkeypatch.setenv("FAKE_MARKER", str(tmp_path / "fired"))
    spec = EpisodeSpec("fake", "User_0", 0)
    with pytest.raises(RateLimited):
        run_episode(spec, adapter(), PERSON, make_market(), tmp_path)
    meta_path = spec.dir(tmp_path) / "episode_meta.json"
    rate_limited_session_id = json.loads(meta_path.read_text())["session_id"]

    meta = run_episode(spec, adapter(), PERSON, make_market(), tmp_path)
    assert meta["status"] == "complete"
    assert meta["session_id"] != rate_limited_session_id


def test_restart_after_crash_keeps_picks(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "5")
    spec, meta = run(tmp_path, max_continuations=0)
    assert meta["status"] == "failed"
    state = json.loads((spec.dir(tmp_path) / "state.json").read_text())
    assert len(state["picks"]) == 5
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "23")
    meta2 = run_episode(spec, adapter(), PERSON, make_market(), tmp_path, max_continuations=3)
    assert meta2["status"] == "complete" and meta2["calls"][0] == meta["calls"][0]
    traj = json.loads((spec.dir(tmp_path) / "trajectory.json").read_text())
    assert len(traj["selections"]) == 23


def test_resubmitted_failed_episode_gets_its_own_budget(tmp_path, monkeypatch):
    """Ruling R6: the continuation budget applies per invocation, so an
    operator resubmitting a failed episode with the SAME max_continuations
    still gets to make calls, rather than immediately failing because the
    earlier invocation's calls already used up the (shared) budget."""
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "5")
    spec, meta = run(tmp_path, max_continuations=0)
    assert meta["status"] == "failed" and len(meta["calls"]) == 1

    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "23")
    meta2 = run_episode(spec, adapter(), PERSON, make_market(), tmp_path, max_continuations=0)
    assert meta2["status"] == "complete"
    assert meta2["calls"][0] == meta["calls"][0]
    assert len(meta2["calls"]) == 2 and meta2["calls"][1]["kind"] == "resume"
    traj = json.loads((spec.dir(tmp_path) / "trajectory.json").read_text())
    assert len(traj["selections"]) == 23
