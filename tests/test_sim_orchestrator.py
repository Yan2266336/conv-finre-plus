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
