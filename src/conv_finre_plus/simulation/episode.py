"""One agent, one participant, one run: start, resume, finish (spec §3.3)."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set

from .harness import HarnessAdapter
from .participants import Participant
from .platform_data import PlatformMarket
from .server import EnvServer, short_socket_dir, write_wrapper
from .task_prompt import render_task

SRC_DIR = Path(__file__).resolve().parents[2]
CONTINUE_PROMPT = "Please continue the exercise. Run `cfp-market status` to see where you are."


def first_prompt(task_text: str, resumed: bool) -> str:
    """The whole task travels in the prompt: a harness restricted to
    `cfp-market` cannot open files, and none of them should need to."""
    note = ("\n\nYou have already made some selections in this exercise; run "
            "`cfp-market portfolio` to see them, then continue." if resumed else "")
    return task_text + note + "\n\nBegin now."


class RateLimited(Exception):
    """The harness was throttled; the episode can be retried later as is."""


class SessionInterrupted(Exception):
    """terminate_all_sessions() ended this harness call (or refused to start
    it); the episode stops as 'interrupted' and can be resumed later."""

    def __init__(self, cmd, stdout: Any = None, stderr: Any = None) -> None:
        super().__init__(f"harness call interrupted: {cmd!r}")
        self.stdout, self.stderr = stdout, stderr


@dataclass(frozen=True)
class EpisodeSpec:
    harness: str
    user_id: str
    run_idx: int

    def dir(self, root: str | Path) -> Path:
        return Path(root) / self.harness / self.user_id / f"run_{self.run_idx}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _end_group(pgid: int, grace: float) -> None:
    """SIGTERM whatever is left in the group, then SIGKILL after `grace` s."""
    if not _group_alive(pgid):
        return
    _signal_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not _group_alive(pgid):
            return
        time.sleep(0.05)
    _signal_group(pgid, signal.SIGKILL)


# Ruling R14: every live harness process group, so an interrupt can end them
# all. Harness children lead their own sessions, so neither the terminal's
# SIGINT nor SLURM's SIGTERM reaches them on its own. RLock: the orchestrator's
# signal handler may call terminate_all_sessions() on a thread that holds it.
_SESSIONS_LOCK = threading.RLock()
_SESSIONS: Set[int] = set()
_TERMINATED: Set[int] = set()
_closed = False


def live_sessions() -> Set[int]:
    """The process-group ids of the harness calls in flight right now."""
    with _SESSIONS_LOCK:
        return set(_SESSIONS)


def terminate_all_sessions(grace: float = 5.0) -> None:
    """SIGTERM every registered harness group, SIGKILL whatever is left after
    `grace` s, and refuse to start new groups until reset_sessions()."""
    global _closed
    with _SESSIONS_LOCK:
        _closed = True
        groups = set(_SESSIONS)
        _TERMINATED.update(groups)
    for pgid in groups:
        _signal_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and any(_group_alive(g) for g in groups):
        time.sleep(0.05)
    for pgid in groups:
        if _group_alive(pgid):
            _signal_group(pgid, signal.SIGKILL)


def reset_sessions() -> None:
    """Allow harness groups to start again (start of a batch; tests)."""
    global _closed
    with _SESSIONS_LOCK:
        _closed = False


def run_in_session(cmd, *, cwd=None, env=None, capture_output: bool = True,
                   text: bool = True, timeout: Optional[float] = None
                   ) -> subprocess.CompletedProcess:
    """Like subprocess.run, but the child leads its own process group, and the
    whole group is ended on timeout -- and after a normal exit, so a harness
    that backgrounds a process cannot leave it running. Raises
    subprocess.TimeoutExpired (with the output so far) on timeout, and
    SessionInterrupted if terminate_all_sessions() ended the group."""
    pipe = subprocess.PIPE if capture_output else None
    with _SESSIONS_LOCK:
        # Registered under the lock, so terminate_all_sessions() either sees
        # this group or has already closed the registry and we never start.
        if _closed:
            raise SessionInterrupted(cmd)
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=pipe, stderr=pipe, text=text,
                                start_new_session=True)
        _SESSIONS.add(proc.pid)
    # Reader threads rather than communicate(): a grandchild holding our pipes
    # open must not keep us waiting after the direct child has exited.
    collected: Dict[str, Any] = {"stdout": None, "stderr": None}

    def drain(name: str, stream) -> None:
        collected[name] = stream.read()

    readers = [threading.Thread(target=drain, args=(name, stream), daemon=True)
               for name, stream in (("stdout", proc.stdout), ("stderr", proc.stderr))
               if stream is not None]
    for t in readers:
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _signal_group(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _signal_group(proc.pid, signal.SIGKILL)
            proc.wait()
    finally:
        if proc.returncode is None:  # interrupted while waiting
            _signal_group(proc.pid, signal.SIGKILL)
            proc.wait()
        _end_group(proc.pid, grace=0 if timed_out else 5)
        with _SESSIONS_LOCK:
            _SESSIONS.discard(proc.pid)
            interrupted = proc.pid in _TERMINATED
            _TERMINATED.discard(proc.pid)
        for t in readers:
            t.join(timeout=5)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    if interrupted:
        raise SessionInterrupted(cmd, stdout=collected["stdout"], stderr=collected["stderr"])
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout, output=collected["stdout"],
                                        stderr=collected["stderr"])
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout=collected["stdout"],
                                       stderr=collected["stderr"])


def _counts(call: Dict[str, Any]) -> bool:
    """Whether a call is charged to the continuation budget and may be resumed:
    rate-limited and interrupted calls are neither."""
    return not (call.get("rate_limited") or call.get("interrupted"))


def run_episode(spec: EpisodeSpec, adapter: HarnessAdapter, participant: Participant,
                market: PlatformMarket, root: str | Path, *,
                runner: Callable[..., subprocess.CompletedProcess] = run_in_session,
                python: str = sys.executable, src_dir: Path = SRC_DIR,
                max_continuations: int = 3,
                harness_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # Absolute everywhere downstream: the child runs in the workspace, so a
    # relative bin dir on PATH (or codex -C) would resolve against the wrong cwd.
    ep = spec.dir(root).resolve()
    meta_path = ep / "episode_meta.json"
    meta: Dict[str, Any] = (json.loads(meta_path.read_text(encoding="utf-8"))
                            if meta_path.exists() else {})
    if meta.get("status") == "complete":
        return meta

    workspace, bin_dir, transcript = ep / "workspace", ep / "bin", ep / "transcript"
    for d in (workspace, bin_dir, transcript):
        d.mkdir(parents=True, exist_ok=True)
    task_text = render_task(participant.persona)
    (workspace / "TASK.md").write_text(task_text, encoding="utf-8")

    meta.update({"harness": spec.harness, "user_id": spec.user_id,
                 "run_idx": spec.run_idx, "status": "running"})
    meta.setdefault("calls", [])
    meta.setdefault("started_at", _now())
    if harness_info is not None:
        meta["harness_info"] = harness_info
    if adapter.session == "preassign" and not meta.get("session_id"):
        meta["session_id"] = str(uuid.uuid4())
    # Ruling R6: the continuation budget is per invocation of run_episode, not
    # per episode overall — a resubmitted "failed" episode gets its own fresh
    # max_continuations rather than being charged for calls made earlier.
    invocation_start = len(meta["calls"])

    sock_dir = short_socket_dir()
    socket_path = sock_dir / "env.sock"
    write_wrapper(bin_dir / "cfp-market", python, src_dir, socket_path)
    server = EnvServer(market, ep / "state.json", ep / "env_log.jsonl", socket_path)
    server.start()
    in_flight: Optional[BaseException] = None
    try:
        while not server.env.finished:
            counted = [c for c in meta["calls"] if _counts(c)]
            counted_this_call = [c for c in meta["calls"][invocation_start:] if _counts(c)]
            if len(counted_this_call) > max_continuations:
                meta["status"] = "failed"
                meta["failure"] = (f"{len(server.env.picks)} of 23 selections after "
                                   f"{len(counted)} calls ({len(counted_this_call)} this run)")
                break

            # Ruling R2: a preassigned session id that was rate-limited last call
            # was never established with the harness; reusing it for the next
            # first/fresh call risks a real harness rejecting a re-registered id.
            # Ruling R14: likewise for a call an interrupt killed mid-flight.
            last_call = meta["calls"][-1] if meta["calls"] else None
            last_rate_limited = bool(last_call and not _counts(last_call))

            cmd = None
            if counted and adapter.resume and meta.get("session_id"):
                cmd = adapter.resume_command(CONTINUE_PROMPT, meta["session_id"], workspace)
                kind = "resume"
            if cmd is None:
                if (counted or last_rate_limited) and adapter.session == "preassign":
                    meta["session_id"] = str(uuid.uuid4())
                prompt = first_prompt(task_text, resumed=bool(server.env.picks))
                cmd = adapter.first_command(prompt, meta.get("session_id"), workspace)
                kind = "first" if not counted else "fresh"

            env = adapter.child_env(os.environ)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env["CFP_MARKET_SOCKET"] = str(socket_path)
            before, started = len(server.env.picks), time.time()
            interrupted = False
            try:
                result = runner(cmd, cwd=str(workspace), env=env, capture_output=True,
                                text=True, timeout=adapter.timeout_seconds)
                code, out, err = result.returncode, _text(result.stdout), _text(result.stderr)
            except subprocess.TimeoutExpired as exc:
                code, out = None, _text(exc.stdout)
                err = _text(exc.stderr) + f"\n[timed out after {adapter.timeout_seconds}s]"
            except SessionInterrupted as exc:
                interrupted = True
                code, out = None, _text(exc.stdout)
                err = _text(exc.stderr) + "\n[interrupted: harness process group terminated]"

            k = len(meta["calls"])
            (transcript / f"call_{k}.stdout").write_text(out, encoding="utf-8")
            (transcript / f"call_{k}.stderr").write_text(err, encoding="utf-8")
            if adapter.session == "parse":
                meta["session_id"] = adapter.extract_session_id(out) or meta.get("session_id")
            call = {"kind": kind, "session_id": meta.get("session_id"), "returncode": code, "seconds": round(time.time() - started, 1),
                    "picks_before": before, "picks_after": len(server.env.picks)}
            # A killed call is never classified as rate-limited (R14).
            limited = (not interrupted and len(server.env.picks) == before and code != 0
                       and adapter.is_rate_limited(out, err))
            if limited:
                call["rate_limited"] = True
            if interrupted:
                call["interrupted"] = True
            meta["calls"].append(call)
            _write_json(meta_path, meta)
            if interrupted:
                if not server.env.finished:
                    meta["status"] = "interrupted"
                    meta.pop("failure", None)  # R15: no stale failure from a past run
                break
            if limited:
                meta["status"] = "rate_limited"
                raise RateLimited(f"{spec}: {err.strip()[:200]}")

        if server.env.finished:
            meta["status"] = "complete"
            meta.pop("failure", None)
            traj = server.env.trajectory()
            traj["source"] = {"kind": spec.harness, "run_idx": spec.run_idx,
                              "user_id": spec.user_id}
            _write_json(ep / "trajectory.json", traj)
            from .audit import audit_episode
            meta["audit"] = audit_episode(ep)
            if meta["audit"]["violations"]:
                meta["status"] = "audit_flag"
    except BaseException as exc:
        in_flight = exc
        raise
    finally:
        server.stop()
        shutil.rmtree(sock_dir, ignore_errors=True)
        if meta.get("status") == "running":
            if isinstance(in_flight, KeyboardInterrupt):
                meta["status"] = "interrupted"  # R14 item 6: resumable, not an error
                meta.pop("failure", None)       # R15: no stale failure from a past run
            else:
                meta["status"] = "error"
                meta["failure"] = (f"{type(in_flight).__name__}: {in_flight}" if in_flight
                                   else "episode ended without a status")
        meta["resets"] = server.env.resets
        meta["selections_made"] = len(server.env.picks)
        if meta["status"] in ("rate_limited", "interrupted"):
            meta.pop("finished_at", None)
        else:
            meta["finished_at"] = _now()
        _write_json(meta_path, meta)
    return meta
