import threading

import pytest
from pydantic import ValidationError

from conv_finre_plus.simulation.episode import EpisodeSpec, RateLimited
from conv_finre_plus.simulation.orchestrator import (load_simulation_config, plan_episodes,
                                                      run_all, run_with_backoff)


def test_plan_full_and_pilot():
    users = ["User_0", "User_1", "User_2"]
    full = plan_episodes(["a", "b"], users, runs=3)
    assert len(full) == 18 and EpisodeSpec("b", "User_2", 2) in full
    pilot = plan_episodes(["a", "b"], users, runs=3, pilot=True)
    assert pilot == [EpisodeSpec("a", "User_0", 0), EpisodeSpec("a", "User_1", 0),
                     EpisodeSpec("b", "User_0", 0), EpisodeSpec("b", "User_1", 0)]


def test_backoff_retries_then_succeeds():
    calls, sleeps = [], []

    def episode(*a, **k):
        calls.append(1)
        if len(calls) < 3:
            raise RateLimited("slow down")
        return {"status": "complete"}

    meta = run_with_backoff(EpisodeSpec("a", "User_0", 0), None, None, None, "/r",
                            episode_fn=episode, sleep=sleeps.append, base_delay=60)
    assert meta["status"] == "complete" and sleeps == [60, 120]


def test_backoff_gives_up():
    def episode(*a, **k):
        raise RateLimited("no")
    meta = run_with_backoff(EpisodeSpec("a", "User_0", 0), None, None, None, "/r",
                            episode_fn=episode, sleep=lambda s: None, max_retries=2)
    assert meta["status"] == "rate_limited"


def test_run_all_respects_per_harness_concurrency():
    active, peak, lock = {"a": 0, "b": 0}, {"a": 0, "b": 0}, threading.Lock()
    gate = threading.Event()

    def episode(spec, *a, **k):
        with lock:
            active[spec.harness] += 1
            peak[spec.harness] = max(peak[spec.harness], active[spec.harness])
        gate.wait(0.05)
        with lock:
            active[spec.harness] -= 1
        return {"status": "complete", "harness": spec.harness}

    specs = plan_episodes(["a", "b"], [f"User_{i}" for i in range(6)], runs=1)
    people = {f"User_{i}": object() for i in range(6)}
    results = run_all(specs, {"a": None, "b": None}, people, None, "/r",
                      {"a": 1, "b": 3}, episode_fn=episode)
    assert len(results) == 12 and peak["a"] == 1 and peak["b"] <= 3


def test_run_all_keeps_going_when_one_episode_errors():
    def episode(spec, *a, **k):
        if spec.user_id == "User_1":
            raise RuntimeError("boom")
        return {"status": "complete", "user_id": spec.user_id, "harness": spec.harness}

    specs = plan_episodes(["a"], ["User_0", "User_1", "User_2"], runs=1)
    people = {f"User_{i}": object() for i in range(3)}
    results = run_all(specs, {"a": None}, people, None, "/r", {"a": 1}, episode_fn=episode)

    assert len(results) == 3
    by_user = {r["user_id"]: r for r in results}
    assert by_user["User_0"]["status"] == "complete"
    assert by_user["User_2"]["status"] == "complete"
    assert by_user["User_1"]["status"] == "error"
    assert "RuntimeError" in by_user["User_1"]["failure"]
    assert "boom" in by_user["User_1"]["failure"]


def test_config_rejects_unknown_key(tmp_path):
    bad = tmp_path / "run.yaml"
    bad.write_text("output_root: outputs/x\nnonexistent_key: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_simulation_config(bad)

    # The committed default config must still load cleanly.
    load_simulation_config("configs/simulation/run.yaml")


def test_circuit_breaker_stops_a_failing_harness(capsys):
    """F6 / Ruling R12: five consecutive zero-selection failures open the
    circuit for that harness only."""
    called = []

    def episode(spec, *a, **k):
        called.append(spec)
        if spec.harness == "a":
            status = ["failed", "rate_limited", "error"][len(called) % 3]
            return {"status": status, "harness": "a", "user_id": spec.user_id,
                    "run_idx": spec.run_idx, "selections_made": 0}
        return {"status": "complete", "harness": "b", "user_id": spec.user_id,
                "selections_made": 23}

    users = [f"User_{i}" for i in range(8)]
    specs = plan_episodes(["a", "b"], users, runs=1)
    results = run_all(specs, {"a": None, "b": None}, {u: object() for u in users}, None,
                      "/r", {"a": 1, "b": 1}, episode_fn=episode)
    a_results = [r for s, r in zip(specs, results) if s.harness == "a"]
    assert [r["status"] for r in a_results[5:]] == ["circuit_open"] * 3
    assert sum(1 for s in called if s.harness == "a") == 5
    assert all(r["status"] == "complete" for s, r in zip(specs, results) if s.harness == "b")
    assert a_results[5]["user_id"] == "User_5" and a_results[5]["harness"] == "a"
    assert capsys.readouterr().err.count("circuit open") == 1


def test_circuit_breaker_resets_on_progress():
    """A failure that made selections, or a success, breaks the streak."""
    def episode(spec, *a, **k):
        n = int(spec.user_id.split("_")[1])
        made = 4 if n == 3 else 0  # missing selections_made counts as 0 below
        meta = {"status": "failed", "harness": "a", "user_id": spec.user_id}
        if made:
            meta["selections_made"] = made
        return meta

    users = [f"User_{i}" for i in range(9)]
    specs = plan_episodes(["a"], users, runs=1)
    results = run_all(specs, {"a": None}, {u: object() for u in users}, None, "/r",
                      {"a": 1}, episode_fn=episode)
    # streak: 0,1,2 (3) -> reset at 3 -> 4..8 is five more -> nothing left to skip
    assert [r["status"] for r in results] == ["failed"] * 9


def test_harnesses_run_at_the_same_time():
    """F7: one pool per harness, so harness b does not wait for all of a."""
    events, lock = [], threading.Lock()

    def episode(spec, *a, **k):
        with lock:
            events.append(("start", spec.harness, spec.user_id))
        threading.Event().wait(0.05)
        with lock:
            events.append(("end", spec.harness, spec.user_id))
        return {"status": "complete", "harness": spec.harness, "user_id": spec.user_id,
                "run_idx": spec.run_idx}

    users = [f"User_{i}" for i in range(4)]
    specs = plan_episodes(["a", "b"], users, runs=1)
    results = run_all(specs, {"a": None, "b": None}, {u: object() for u in users}, None,
                      "/r", {"a": 1, "b": 1}, episode_fn=episode)
    assert [(r["harness"], r["user_id"]) for r in results] == [(s.harness, s.user_id)
                                                                for s in specs]
    last_a_end = max(i for i, e in enumerate(events) if e[0] == "end" and e[1] == "a")
    first_a_end = min(i for i, e in enumerate(events) if e[0] == "end" and e[1] == "a")
    first_b_start = min(i for i, e in enumerate(events) if e[0] == "start" and e[1] == "b")
    assert first_b_start < last_a_end
    # stronger: b starts alongside the very first a episode, not behind the queue
    assert first_b_start < first_a_end


def test_main_passes_harness_model_in_info(monkeypatch, tmp_path):
    """F5: the harness record in episode meta names the pinned model."""
    from conv_finre_plus.simulation import orchestrator
    from conv_finre_plus.simulation.harness import HarnessAdapter

    captured = {}
    ad = HarnessAdapter(name="a", first=["a", "{prompt}"], version=["a", "--version"],
                        model="model-x")
    monkeypatch.setattr("conv_finre_plus.simulation.harness.load_adapters", lambda p: {"a": ad})
    monkeypatch.setattr("conv_finre_plus.simulation.harness.probe_version", lambda a: "1.2.3")
    monkeypatch.setattr("conv_finre_plus.simulation.participants.load_participants",
                        lambda q, t: [type("P", (), {"user_id": "User_0"})()])
    monkeypatch.setattr("conv_finre_plus.simulation.platform_data.load_platform_market",
                        lambda p: None)
    monkeypatch.setattr("multi_llm_finre.env.load_dotenv_file", lambda *a, **k: None)

    def fake_run_all(specs, adapters, people, market, root, conc, **kw):
        captured.update(kw, root=root)
        return []
    monkeypatch.setattr(orchestrator, "run_all", fake_run_all)
    cfg = tmp_path / "run.yaml"
    cfg.write_text("output_root: rel/out\nharnesses: [a]\nruns: 1\n")
    monkeypatch.chdir(tmp_path)
    assert orchestrator.main(["--config", str(cfg)]) == 0
    assert captured["harness_info"]["a"]["model"] == "model-x"
    assert captured["harness_info"]["a"]["version"] == "1.2.3"
    assert str(captured["root"]) == str((tmp_path / "rel" / "out").resolve())


@pytest.fixture
def stop_flag():
    from conv_finre_plus.simulation import orchestrator
    orchestrator.STOP.clear()
    yield orchestrator.STOP
    orchestrator.STOP.clear()


def test_run_all_stops_on_keyboard_interrupt(monkeypatch, stop_flag):
    """R14 items 1-2: Ctrl-C after the first episode starts runs no queued
    episode, ends live harness groups, waits for the running job's cleanup
    and re-raises KeyboardInterrupt."""
    import _thread
    import time

    from conv_finre_plus.simulation import orchestrator

    terminated, started, finished = [], [], []
    monkeypatch.setattr(orchestrator, "terminate_all_sessions",
                        lambda grace=5.0: terminated.append(grace))

    def episode(spec, *a, **k):
        started.append(spec.user_id)
        if len(started) == 1:
            _thread.interrupt_main()  # what Ctrl-C does
            time.sleep(1.5)           # the episode's own cleanup, > the 0.5 s poll
        finished.append(spec.user_id)
        return {"status": "complete", "harness": spec.harness, "user_id": spec.user_id,
                "run_idx": spec.run_idx, "selections_made": 23}

    users = [f"User_{i}" for i in range(5)]
    specs = plan_episodes(["a"], users, runs=1)
    with pytest.raises(KeyboardInterrupt) as info:
        run_all(specs, {"a": None}, {u: object() for u in users}, None, "/r", {"a": 1},
                episode_fn=episode)
    assert stop_flag.is_set() and terminated
    assert started == finished == ["User_0"]  # cleanup finished before the raise
    results = info.value.results
    assert [r["status"] for r in results] == ["complete"] + ["interrupted"] * 4
    assert all(r["not_started"] for r in results[1:])
    assert [(r["harness"], r["user_id"], r["run_idx"]) for r in results] == [
        (s.harness, s.user_id, s.run_idx) for s in specs]
    time.sleep(0.2)
    assert started == ["User_0"]  # nothing queued ran afterwards either


def test_run_all_stops_when_the_flag_is_set(monkeypatch, stop_flag):
    """R14 item 1: a job that sees the stop flag returns 'interrupted' unrun,
    and run_all then raises KeyboardInterrupt."""
    from conv_finre_plus.simulation import orchestrator

    monkeypatch.setattr(orchestrator, "terminate_all_sessions", lambda grace=5.0: None)
    started = []

    def episode(spec, *a, **k):
        started.append(spec)
        stop_flag.set()
        return {"status": "complete", "harness": spec.harness, "user_id": spec.user_id,
                "run_idx": spec.run_idx}

    users = [f"User_{i}" for i in range(4)]
    specs = plan_episodes(["a", "b"], users, runs=1)
    with pytest.raises(KeyboardInterrupt) as info:
        run_all(specs, {"a": None, "b": None}, {u: object() for u in users}, None, "/r",
                {"a": 1, "b": 1}, episode_fn=episode)
    assert len(started) < len(specs)
    assert sum(r["status"] == "interrupted" for r in info.value.results) == \
        len(specs) - len(started)


def test_backoff_stops_waiting_when_interrupted(stop_flag):
    calls = []

    def episode(*a, **k):
        calls.append(1)
        raise RateLimited("slow down")

    meta = run_with_backoff(EpisodeSpec("a", "User_0", 0), None, None, None, "/r",
                            episode_fn=episode, sleep=lambda s: stop_flag.set())
    assert meta["status"] == "interrupted" and calls == [1]


@pytest.fixture
def signal_state(monkeypatch, stop_flag):
    """Fresh handler state, a recorded terminate_all_sessions and os._exit."""
    from conv_finre_plus.simulation import orchestrator

    calls, exits = [], []

    def fake_exit(code):
        exits.append(code)
        raise SystemExit(code)
    monkeypatch.setattr(orchestrator, "terminate_all_sessions",
                        lambda grace=5.0: calls.append(grace))
    monkeypatch.setattr(orchestrator.os, "_exit", fake_exit)
    orchestrator._reset_signal_state()
    yield calls, exits
    orchestrator._reset_signal_state()


def test_stop_signal_handler_outside_run_all(signal_state, stop_flag):
    """R14 item 4 / R15: outside run_all the first signal raises
    KeyboardInterrupt; a repeat signal only ends groups again; the third
    ends groups at once and exits 130."""
    import signal

    from conv_finre_plus.simulation import orchestrator

    calls, exits = signal_state
    with pytest.raises(KeyboardInterrupt):
        orchestrator._on_stop_signal(signal.SIGTERM, None)
    assert stop_flag.is_set() and calls == [5.0]
    orchestrator._on_stop_signal(signal.SIGINT, None)
    assert calls == [5.0, 5.0] and exits == []
    with pytest.raises(SystemExit):
        orchestrator._on_stop_signal(signal.SIGINT, None)
    assert calls[-1] == 0 and exits == [130]


def test_stop_signal_handler_does_not_raise_while_run_all_polls(signal_state, stop_flag):
    """R15: inside run_all's loop the handler must not raise (a raise inside
    concurrent.futures.wait can leave future locks held); it only sets STOP
    and ends groups, and the loop turns STOP into BatchInterrupted."""
    import signal

    from conv_finre_plus.simulation import orchestrator

    calls, _ = signal_state
    orchestrator._IN_RUN_ALL.set()
    try:
        assert orchestrator._on_stop_signal(signal.SIGTERM, None) is None
    finally:
        orchestrator._IN_RUN_ALL.clear()
    assert stop_flag.is_set() and calls == [5.0]


def test_signal_during_run_all_ends_with_batch_interrupted(signal_state, stop_flag):
    """R15 end to end in-process: a real SIGINT through the installed handler
    while run_all polls; the handler returns normally, run_all raises
    BatchInterrupted, and harness groups are ended only once."""
    import _thread
    import signal
    import time

    from conv_finre_plus.simulation import orchestrator

    calls, _ = signal_state
    handler_outcomes = []

    def recording_handler(signum, frame):
        try:
            orchestrator._on_stop_signal(signum, frame)
        except BaseException as exc:  # noqa: BLE001
            handler_outcomes.append(type(exc).__name__)
            raise
        handler_outcomes.append("returned")

    started = []

    def episode(spec, *a, **k):
        started.append(spec.user_id)
        if len(started) == 1:
            _thread.interrupt_main(signal.SIGINT)
            time.sleep(1.5)
        return {"status": "complete", "harness": spec.harness, "user_id": spec.user_id,
                "run_idx": spec.run_idx}

    users = [f"User_{i}" for i in range(4)]
    specs = plan_episodes(["a"], users, runs=1)
    previous = signal.signal(signal.SIGINT, recording_handler)
    try:
        with pytest.raises(orchestrator.BatchInterrupted) as info:
            run_all(specs, {"a": None}, {u: object() for u in users}, None, "/r", {"a": 1},
                    episode_fn=episode)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert handler_outcomes == ["returned"]
    assert calls == [5.0]  # the except path does not end the groups a second time
    assert started == ["User_0"]
    assert [r["status"] for r in info.value.results] == ["complete"] + ["interrupted"] * 3


def _patch_main_inputs(monkeypatch):
    from conv_finre_plus.simulation.harness import HarnessAdapter

    ad = HarnessAdapter(name="a", first=["a", "{prompt}"], version=["a", "--version"])
    monkeypatch.setattr("conv_finre_plus.simulation.harness.load_adapters", lambda p: {"a": ad})
    monkeypatch.setattr("conv_finre_plus.simulation.harness.probe_version", lambda a: "1")
    monkeypatch.setattr("conv_finre_plus.simulation.participants.load_participants",
                        lambda q, t: [type("P", (), {"user_id": f"User_{i}"})()
                                      for i in range(3)])
    monkeypatch.setattr("conv_finre_plus.simulation.platform_data.load_platform_market",
                        lambda p: None)
    monkeypatch.setattr("multi_llm_finre.env.load_dotenv_file", lambda *a, **k: None)


def test_main_installs_handlers_and_exits_130(monkeypatch, tmp_path, capsys, stop_flag):
    import signal

    from conv_finre_plus.simulation import orchestrator

    _patch_main_inputs(monkeypatch)
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    seen = {}

    def fake_run_all(specs, *a, **kw):
        seen.update({s: signal.getsignal(s) for s in before})
        results = [{"status": "complete", "harness": "a"}] + [
            {"status": "interrupted", "harness": "a", "not_started": True}] * (len(specs) - 1)
        raise orchestrator.BatchInterrupted(results)
    monkeypatch.setattr(orchestrator, "run_all", fake_run_all)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(f"output_root: {tmp_path / 'out'}\nharnesses: [a]\nruns: 1\n")
    assert orchestrator.main(["--config", str(cfg)]) == 130
    assert all(h is orchestrator._on_stop_signal for h in seen.values())
    assert {s: signal.getsignal(s) for s in before} == before
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out == "interrupted: 1 of 3 episodes ran (0 cut off mid-episode), 2 not started"


def test_sigterm_stops_a_running_batch(tmp_path):
    """R14 items 2-4 end to end: SIGTERM to `python -m ...orchestrator` with a
    fake harness mid-call exits 130, kills the harness group and leaves the
    episode 'interrupted'. Only the participant/market loaders are stubbed
    (the real ones need the study data)."""
    import json
    import os
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    fake = Path(__file__).parent / "fake_agent.py"
    (tmp_path / "harnesses.yaml").write_text(json.dumps({"harnesses": {"fake": {
        "first": [sys.executable, str(fake), "{prompt}", "{session_id}"],
        "resume": [sys.executable, str(fake), "{prompt}", "{session_id}"],
        "version": [sys.executable, "-c", "print('fake 1.0')"],
        "session": "preassign", "timeout_seconds": 120}}}))
    (tmp_path / "run.yaml").write_text(json.dumps({
        "output_root": str(tmp_path / "out"), "harness_config": str(tmp_path / "harnesses.yaml"),
        "harnesses": ["fake"], "runs": 2, "concurrency": {"fake": 1}}))
    (tmp_path / "driver.py").write_text(
        "import sys\n"
        "from conv_finre_plus.simulation import participants, platform_data\n"
        "from conv_finre_plus.simulation.participants import Participant\n"
        "import multi_llm_finre.env as envmod\n"
        "from sim_fixtures import make_market\n"
        "participants.load_participants = lambda q, t: [Participant(\n"
        "    user_id='User_0', persona=[('Age?', '25-34')], selections=[])]\n"
        "platform_data.load_platform_market = lambda p: make_market()\n"
        "envmod.load_dotenv_file = lambda *a, **k: None\n"
        "import runpy\n"
        "sys.argv = ['orchestrator', '--config', sys.argv[1]]\n"
        "runpy.run_module('conv_finre_plus.simulation.orchestrator', run_name='__main__', alter_sys=True)\n")
    pidfile = tmp_path / "pids"
    src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, FAKE_MODE="pick_then_hang", FAKE_PICKS_PER_CALL="3",
               FAKE_PIDFILE=str(pidfile),
               PYTHONPATH=os.pathsep.join([str(src), str(Path(__file__).parent)]))
    proc = subprocess.Popen([sys.executable, str(tmp_path / "driver.py"),
                             str(tmp_path / "run.yaml")], env=env, cwd=str(tmp_path),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pids = []
    try:
        deadline = time.time() + 60
        while time.time() < deadline and not (pidfile.exists() and pidfile.read_text().strip()):
            assert proc.poll() is None, proc.communicate()
            time.sleep(0.05)
        pids = [int(x) for x in pidfile.read_text().split()]
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 130, err
        assert "interrupted: 1 of 2 episodes ran (1 cut off mid-episode), 1 not started" in out
        deadline = time.time() + 2
        while time.time() < deadline and any(Path(f"/proc/{p}").exists()
                                             and _not_zombie(p) for p in pids):
            time.sleep(0.05)
        assert not any(Path(f"/proc/{p}").exists() and _not_zombie(p) for p in pids)
        ep = tmp_path / "out" / "fake" / "User_0"
        meta = json.loads((ep / "run_0" / "episode_meta.json").read_text())
        assert meta["status"] == "interrupted" and meta["selections_made"] == 3
        assert not (ep / "run_1").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass


def _not_zombie(pid: int) -> bool:
    from pathlib import Path
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_slurm_script_delivers_the_signal_to_python():
    """R14 item 5: python is the batch step (exec) and gets TERM before the limit."""
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "scripts" / "run_simulation.sh").read_text()
    assert "#SBATCH --signal=B:TERM@120" in text.splitlines()
    assert 'exec "$PY" -m conv_finre_plus.simulation.orchestrator "$@"' in text
