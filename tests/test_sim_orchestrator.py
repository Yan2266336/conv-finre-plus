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
