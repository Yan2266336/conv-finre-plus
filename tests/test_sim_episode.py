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


def test_relative_output_root_completes(tmp_path, monkeypatch):
    """F1: a relative root must not reach the child as a relative PATH entry."""
    monkeypatch.chdir(tmp_path)
    spec = EpisodeSpec("fake", "User_0", 0)
    meta = run_episode(spec, adapter(), PERSON, make_market(), "outputs/cfp_sim")
    assert meta["status"] == "complete"
    assert (tmp_path / "outputs" / "cfp_sim" / "fake" / "User_0" / "run_0"
            / "trajectory.json").exists()


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def test_timeout_kills_the_whole_process_group(tmp_path, monkeypatch):
    """F2: a timed-out harness must not leave its children running."""
    import os
    import signal
    import time

    pidfile = tmp_path / "pids"
    monkeypatch.setenv("FAKE_MODE", "hang_with_grandchild")
    monkeypatch.setenv("FAKE_PIDFILE", str(pidfile))
    slow = HarnessAdapter(name="fake", first=[sys.executable, FAKE, "{prompt}", "{session_id}"],
                          session="preassign", timeout_seconds=2)
    spec = EpisodeSpec("fake", "User_0", 0)
    try:
        meta = run_episode(spec, slow, PERSON, make_market(), tmp_path, max_continuations=0)
        assert meta["status"] == "failed" and meta["calls"][0]["returncode"] is None
        pids = [int(x) for x in pidfile.read_text().split()]
        assert pids
        deadline = time.time() + 3
        while time.time() < deadline and any(_alive(p) for p in pids):
            time.sleep(0.05)
        assert not any(_alive(p) for p in pids)
    finally:
        for pid in (int(x) for x in (pidfile.read_text().split() if pidfile.exists() else [])):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def test_unexpected_exception_marks_error_on_disk(tmp_path):
    """F8: an exception that escapes the loop must not leave status 'running'."""
    def runner(cmd, **kw):
        raise FileNotFoundError("no such harness")
    spec = EpisodeSpec("fake", "User_0", 0)
    with pytest.raises(FileNotFoundError):
        run_episode(spec, adapter(), PERSON, make_market(), tmp_path, runner=runner)
    meta = json.loads((spec.dir(tmp_path) / "episode_meta.json").read_text())
    assert meta["status"] == "error"
    assert meta["failure"].startswith("FileNotFoundError: ") and "no such harness" in meta["failure"]


def test_call_records_session_id(tmp_path):
    _, meta = run(tmp_path)
    assert meta["calls"][0]["session_id"] == meta["session_id"]


def test_rate_limited_meta_has_no_finished_at(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "rate_limit_once")
    monkeypatch.setenv("FAKE_MARKER", str(tmp_path / "fired"))
    spec = EpisodeSpec("fake", "User_0", 0)
    with pytest.raises(RateLimited):
        run_episode(spec, adapter(), PERSON, make_market(), tmp_path)
    meta = json.loads((spec.dir(tmp_path) / "episode_meta.json").read_text())
    assert meta["status"] == "rate_limited" and "finished_at" not in meta


def _wait_for_pids(pidfile: Path, timeout: float = 30.0):
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pidfile.exists() and pidfile.read_text().strip():
            return [int(x) for x in pidfile.read_text().split()]
        time.sleep(0.05)
    raise AssertionError("fake agent never started its grandchild")


def _kill_all(pidfile: Path):
    import os
    import signal
    for pid in (int(x) for x in (pidfile.read_text().split() if pidfile.exists() else [])):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def test_terminate_all_sessions_kills_registered_groups(tmp_path):
    """R14 item 3: a live harness group (child + grandchild) is registered and
    terminate_all_sessions ends it within its grace period."""
    import os
    import threading
    import time

    from conv_finre_plus.simulation.episode import (SessionInterrupted, live_sessions,
                                                    reset_sessions, run_in_session,
                                                    terminate_all_sessions)

    pidfile = tmp_path / "pids"
    env = dict(os.environ, FAKE_MODE="hang_with_grandchild", FAKE_PIDFILE=str(pidfile))
    outcome = {}

    def call():
        try:
            outcome["result"] = run_in_session([sys.executable, FAKE, "p", "s"], env=env,
                                               timeout=120)
        except BaseException as exc:  # noqa: BLE001
            outcome["exc"] = exc

    worker = threading.Thread(target=call)
    try:
        worker.start()
        pids = _wait_for_pids(pidfile)
        assert len(pids) == 2 and pids[0] in live_sessions()
        started = time.monotonic()
        terminate_all_sessions(grace=2.0)
        while time.monotonic() - started < 3.0 and any(_alive(p) for p in pids):
            time.sleep(0.05)
        assert not any(_alive(p) for p in pids)
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert isinstance(outcome.get("exc"), SessionInterrupted)
        assert live_sessions() == set()
        # once closed, no new harness group may start until reset
        with pytest.raises(SessionInterrupted):
            run_in_session([sys.executable, "-c", "pass"])
    finally:
        reset_sessions()
        _kill_all(pidfile)
        worker.join(timeout=10)
    assert run_in_session([sys.executable, "-c", "print('ok')"]).stdout.strip() == "ok"


def test_interrupted_call_ends_episode_interrupted_and_resumes(tmp_path, monkeypatch):
    """R14 items 3/6: a harness call killed by terminate_all_sessions ends the
    episode as 'interrupted' (not running, not rate-limited), keeps its state,
    and a later run_episode resumes it."""
    import threading

    from conv_finre_plus.simulation.episode import reset_sessions, terminate_all_sessions

    pidfile = tmp_path / "pids"
    monkeypatch.setenv("FAKE_MODE", "pick_then_hang")
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "5")
    monkeypatch.setenv("FAKE_PIDFILE", str(pidfile))
    spec = EpisodeSpec("fake", "User_0", 0)
    outcome = {}

    def go():
        outcome["meta"] = run_episode(spec, adapter(), PERSON, make_market(), tmp_path)

    worker = threading.Thread(target=go)
    try:
        worker.start()
        _wait_for_pids(pidfile)
        terminate_all_sessions(grace=2.0)
        worker.join(timeout=20)
        assert not worker.is_alive()
    finally:
        reset_sessions()
        _kill_all(pidfile)
        worker.join(timeout=10)

    ep = spec.dir(tmp_path)
    meta = outcome["meta"]
    on_disk = json.loads((ep / "episode_meta.json").read_text())
    assert meta["status"] == on_disk["status"] == "interrupted"
    assert "failure" not in on_disk
    assert len(meta["calls"]) == 1
    call = meta["calls"][0]
    assert call["interrupted"] is True and not call.get("rate_limited")
    assert call["returncode"] is None and call["picks_after"] == 5
    assert "finished_at" not in on_disk and on_disk["selections_made"] == 5
    assert len(json.loads((ep / "state.json").read_text())["picks"]) == 5

    monkeypatch.setenv("FAKE_MODE", "ok")
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "23")
    meta2 = run_episode(spec, adapter(), PERSON, make_market(), tmp_path, max_continuations=0)
    assert meta2["status"] == "complete"
    assert meta2["calls"][0] == call and len(meta2["calls"]) == 2
    # the killed call may never have established its preassigned session
    assert meta2["calls"][1]["kind"] == "first"
    assert meta2["calls"][1]["session_id"] != call["session_id"]
    traj = json.loads((ep / "trajectory.json").read_text())
    assert len(traj["selections"]) == 23


def test_keyboard_interrupt_marks_interrupted_on_disk(tmp_path, monkeypatch):
    """R14 item 6: an interrupt during a call leaves 'interrupted', not
    'running'/'error'; R15: a stale failure from an earlier run is dropped."""
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "2")
    spec, first = run(tmp_path, max_continuations=0)
    assert first["status"] == "failed" and first["failure"]

    def runner(cmd, **kw):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run_episode(spec, adapter(), PERSON, make_market(), tmp_path, runner=runner)
    meta = json.loads((spec.dir(tmp_path) / "episode_meta.json").read_text())
    assert meta["status"] == "interrupted" and "finished_at" not in meta
    assert "failure" not in meta
