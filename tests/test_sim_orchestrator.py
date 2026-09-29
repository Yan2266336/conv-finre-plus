import threading

from conv_finre_plus.simulation.episode import EpisodeSpec, RateLimited
from conv_finre_plus.simulation.orchestrator import plan_episodes, run_all, run_with_backoff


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
