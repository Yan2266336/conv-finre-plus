"""Run every (harness, participant, run) episode, resumably (spec §3.5)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .episode import (EpisodeSpec, RateLimited, reset_sessions, run_episode,
                      terminate_all_sessions)

DEFAULT_HARNESSES = ["claude_code", "codex", "deepseek_harness", "openclaw"]

# Ruling R14: set on Ctrl-C / SIGTERM; no episode starts once it is set.
STOP = threading.Event()
# Ruling R15: set while run_all is polling/cleaning up. The signal handler
# then only sets STOP (the loop turns it into BatchInterrupted at a safe
# point) instead of raising inside concurrent.futures internals.
_IN_RUN_ALL = threading.Event()
_signal_state = {"count": 0, "sessions_ended": False}


def _reset_signal_state() -> None:
    _signal_state.update(count=0, sessions_ended=False)


class BatchInterrupted(KeyboardInterrupt):
    """run_all was interrupted; `results` holds one entry per spec, with
    status 'interrupted' for every episode that never ran."""

    def __init__(self, results: List[Dict[str, Any]]) -> None:
        super().__init__("batch interrupted")
        self.results = results


def _interrupted(spec: EpisodeSpec) -> Dict[str, Any]:
    """Result for an episode that was never started because of an interrupt."""
    return {"status": "interrupted", "harness": spec.harness, "user_id": spec.user_id,
            "run_idx": spec.run_idx, "not_started": True}


def _stoppable_sleep(seconds: float) -> None:
    STOP.wait(seconds)


class SimulationRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_root: str = "outputs/cfp_sim"
    platform_market_path: str = "data/market/multi_intradays_20251021.json"
    questionnaire_path: str = "data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx"
    trajectories_dir: str = "data/trajectories"
    harness_config: str = "configs/simulation/harnesses.yaml"
    harnesses: List[str] = Field(default_factory=lambda: list(DEFAULT_HARNESSES))
    runs: int = 3
    max_continuations: int = 3
    concurrency: Dict[str, int] = Field(default_factory=dict)


def load_simulation_config(path: str | Path) -> SimulationRunConfig:
    return SimulationRunConfig.model_validate(
        yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def plan_episodes(harnesses: Sequence[str], user_ids: Sequence[str], runs: int,
                  pilot: bool = False) -> List[EpisodeSpec]:
    users = list(user_ids)[:2] if pilot else list(user_ids)
    run_range = [0] if pilot else list(range(runs))
    return [EpisodeSpec(h, u, r) for h in harnesses for u in users for r in run_range]


def run_with_backoff(spec: EpisodeSpec, adapter, participant, market, root, *,
                     episode_fn: Callable[..., Dict[str, Any]] = run_episode,
                     sleep: Callable[[float], None] = _stoppable_sleep,
                     max_retries: int = 8, base_delay: float = 60,
                     **kwargs) -> Dict[str, Any]:
    for attempt in range(max_retries + 1):
        try:
            return episode_fn(spec, adapter, participant, market, root, **kwargs)
        except RateLimited as exc:
            if attempt == max_retries:
                return {"status": "rate_limited", "harness": spec.harness,
                        "user_id": spec.user_id, "run_idx": spec.run_idx,
                        "failure": str(exc)}
            sleep(min(3600.0, base_delay * 2 ** attempt))
            if STOP.is_set():  # interrupted while backing off: do not retry
                return _interrupted(spec)
    raise AssertionError("unreachable")


CIRCUIT_LIMIT = 5
_CIRCUIT_STATUSES = {"failed", "rate_limited", "error"}


def run_all(specs: Sequence[EpisodeSpec], adapters: Dict[str, Any],
            participants: Dict[str, Any], market, root, concurrency: Dict[str, int], *,
            episode_fn: Callable[..., Dict[str, Any]] = run_episode,
            sleep: Callable[[float], None] = _stoppable_sleep, max_continuations: int = 3,
            harness_info: Optional[Dict[str, Dict[str, Any]]] = None,
            circuit_limit: int = CIRCUIT_LIMIT) -> List[Dict[str, Any]]:
    """Each harness gets its own pool (max_workers = its concurrency) and all
    pools run at once. Results come back in the order of `specs`.

    Circuit breaker (Ruling R12): after `circuit_limit` consecutive finished
    episodes of one harness that failed without a single selection, no new
    episode of that harness is started; the rest return status circuit_open.

    Interrupt (Ruling R14): on KeyboardInterrupt, or once STOP is set, no
    queued episode starts, every live harness process group is terminated,
    the running episodes finish their own cleanup (meta written, server
    stopped), and BatchInterrupted (a KeyboardInterrupt) is raised with one
    result per spec.
    """
    STOP.clear()
    reset_sessions()
    _signal_state["sessions_ended"] = False
    harnesses = sorted({s.harness for s in specs})
    lock = threading.Lock()
    streak = {h: 0 for h in harnesses}
    open_circuit: Dict[str, bool] = {h: False for h in harnesses}

    def record(harness: str, meta: Dict[str, Any]) -> None:
        with lock:
            dead = (meta.get("status") in _CIRCUIT_STATUSES
                    and int(meta.get("selections_made") or 0) == 0)
            streak[harness] = streak[harness] + 1 if dead else 0
            if streak[harness] >= circuit_limit and not open_circuit[harness]:
                open_circuit[harness] = True
                print(f"[circuit open] {harness}: {streak[harness]} consecutive episodes "
                      f"failed without a selection; starting no more {harness} episodes",
                      file=sys.stderr, flush=True)

    # Jobs record their own outcome and the number running: after an
    # interrupt, a future lost mid-submit or a pool thread that is not yet
    # joinable must still be waited for and reported.
    idle = threading.Condition()
    active = [0]
    outcomes: Dict[int, Dict[str, Any]] = {}

    def job(index: int, spec: EpisodeSpec) -> Dict[str, Any]:
        with idle:
            active[0] += 1
        try:
            meta = _interrupted(spec) if STOP.is_set() else started(spec)
            outcomes[index] = meta
            return meta
        finally:
            with idle:
                active[0] -= 1
                idle.notify_all()

    def started(spec: EpisodeSpec) -> Dict[str, Any]:
        with lock:
            if open_circuit[spec.harness]:
                return {"status": "circuit_open", "harness": spec.harness,
                        "user_id": spec.user_id, "run_idx": spec.run_idx,
                        "failure": f"circuit open after {circuit_limit} consecutive "
                                   f"episodes without a selection"}
        kwargs: Dict[str, Any] = {"episode_fn": episode_fn, "sleep": sleep}
        if episode_fn is run_episode:
            kwargs.update(max_continuations=max_continuations,
                          harness_info=(harness_info or {}).get(spec.harness))
        try:
            meta = run_with_backoff(spec, adapters[spec.harness], participants[spec.user_id],
                                    market, root, **kwargs)
        except Exception as exc:  # noqa: BLE001 - one bad episode must not abort the batch
            print(f"[error] {spec.harness} {spec.user_id} run {spec.run_idx}: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            meta = {"status": "error", "harness": spec.harness, "user_id": spec.user_id,
                    "run_idx": spec.run_idx, "failure": f"{type(exc).__name__}: {exc}"}
        else:
            print(f"[{meta.get('status')}] {spec.harness} {spec.user_id} run {spec.run_idx}",
                  flush=True)
        record(spec.harness, meta)
        return meta

    pools = {h: ThreadPoolExecutor(max_workers=max(1, concurrency.get(h, 1)),
                                   thread_name_prefix=f"sim-{h}") for h in harnesses}
    futures: List[Any] = []
    _IN_RUN_ALL.set()
    try:
        for i, s in enumerate(specs):
            futures.append(pools[s.harness].submit(job, i, s))
        pending = set(futures)
        while pending:
            if STOP.is_set():
                raise KeyboardInterrupt
            # A timeout, so the main thread keeps noticing signals and STOP.
            _, pending = wait(pending, timeout=0.5)
        return [f.result() for f in futures]
    except KeyboardInterrupt:
        STOP.set()
        for pool in pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
        if not _signal_state["sessions_ended"]:  # the signal handler may have done it
            terminate_all_sessions()
        # Running episodes now write their meta and stop their servers.
        with idle:
            idle.wait_for(lambda: active[0] == 0)
        results = [outcomes.get(i) or _interrupted(s) for i, s in enumerate(specs)]
        raise BatchInterrupted(results) from None
    finally:
        _IN_RUN_ALL.clear()
        for pool in pools.values():
            pool.shutdown(wait=True)


def _on_stop_signal(signum, frame) -> None:
    """SIGINT/SIGTERM (Rulings R14, R15). Every signal sets STOP and ends every
    harness process group. While run_all is running the handler then just
    returns -- run_all notices STOP within 0.5 s, waits for the running
    episodes' cleanup and raises BatchInterrupted (raising here could fire
    inside concurrent.futures internals and hang the shutdown). Outside
    run_all the first signal raises KeyboardInterrupt. A second signal only
    ends groups again; the third ends them without grace and exits 130 at
    once, skipping the episodes' cleanup (their meta may still say
    'running'; a resubmission resumes them)."""
    _signal_state["count"] += 1
    STOP.set()
    if _signal_state["count"] >= 3:
        terminate_all_sessions(grace=0)
        os._exit(130)
    terminate_all_sessions()
    _signal_state["sessions_ended"] = True
    if _signal_state["count"] == 1 and not _IN_RUN_ALL.is_set():
        raise KeyboardInterrupt(f"signal {signum}")


def main(argv: Optional[List[str]] = None) -> int:
    from multi_llm_finre.env import load_dotenv_file

    from .harness import load_adapters, probe_version
    from .participants import load_participants
    from .platform_data import load_platform_market

    parser = argparse.ArgumentParser(description="Run agentic-user episodes.")
    parser.add_argument("--config", default="configs/simulation/run.yaml")
    parser.add_argument("--harness", action="append", help="repeatable; default: all in config")
    parser.add_argument("--pilot", action="store_true", help="first 2 participants, run 0 only")
    parser.add_argument("--users", help="comma-separated user ids, e.g. User_0,User_3")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--dry-run", action="store_true", help="list episodes, run nothing")
    ns = parser.parse_args(argv)

    load_dotenv_file()
    cfg = load_simulation_config(ns.config)
    harnesses = ns.harness or cfg.harnesses
    adapters = load_adapters(cfg.harness_config)
    missing = [h for h in harnesses if h not in adapters]
    if missing:
        parser.error(f"no adapter configured for {missing}")
    people = {p.user_id: p for p in load_participants(cfg.questionnaire_path, cfg.trajectories_dir)}
    user_ids = sorted(people, key=lambda u: int(u.split("_")[1]))
    if ns.users:
        wanted = [u.strip() for u in ns.users.split(",")]
        unknown = [u for u in wanted if u not in people]
        if unknown:
            parser.error(f"unknown users {unknown}")
        user_ids = wanted
    specs = plan_episodes(harnesses, user_ids, ns.runs or cfg.runs, pilot=ns.pilot)
    print(f"{len(specs)} episodes across {harnesses}", flush=True)
    if ns.dry_run:
        for s in specs:
            print(f"  {s.harness} {s.user_id} run {s.run_idx}")
        return 0

    info = {h: {"name": h, "version": probe_version(adapters[h]),
                "model": adapters[h].model, "command": adapters[h].first}
            for h in harnesses}
    unavailable = [h for h, i in info.items() if i["version"] is None]
    if unavailable:
        print(f"harness not runnable here: {unavailable}", file=sys.stderr)
        return 2
    market = load_platform_market(cfg.platform_market_path)
    installed = {}
    _reset_signal_state()
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            installed[sig] = signal.signal(sig, _on_stop_signal)
    try:
        results = run_all(specs, adapters, people, market, Path(cfg.output_root).resolve(),
                          cfg.concurrency,
                          max_continuations=cfg.max_continuations, harness_info=info)
    except KeyboardInterrupt as exc:
        results = getattr(exc, "results", None)
        if results is None:
            print(f"interrupted: {len(specs)} episodes planned", flush=True)
        else:
            unrun = sum(1 for r in results if r.get("not_started"))
            cut = sum(1 for r in results
                      if r.get("status") == "interrupted" and not r.get("not_started"))
            print(f"interrupted: {len(results) - unrun} of {len(specs)} episodes ran "
                  f"({cut} cut off mid-episode), {unrun} not started", flush=True)
        return 130
    finally:
        for sig, previous in installed.items():
            signal.signal(sig, previous)
    summary: Dict[str, Dict[str, int]] = {}
    for meta in results:
        by = summary.setdefault(meta.get("harness", "?"), {})
        by[meta.get("status", "?")] = by.get(meta.get("status", "?"), 0) + 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
