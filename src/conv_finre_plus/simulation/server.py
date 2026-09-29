"""One platform process per episode (spec §2.4).

The market data and the progress live here, outside the agent's workspace;
the agent only ever sees what `cfp-market` prints.
"""
from __future__ import annotations

import json
import os
import socketserver
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .env import EnvError, MarketEnv
from .platform_data import PlatformMarket

_MUTATING = ("pick", "reset")


def short_socket_dir() -> Path:
    """Unix socket paths are limited to ~107 bytes, so keep them short."""
    base = "/tmp" if os.path.isdir("/tmp") else None
    return Path(tempfile.mkdtemp(prefix="cfp-", dir=base))


class EnvServer:
    def __init__(self, market: PlatformMarket, state_path: Path, log_path: Path,
                 socket_path: Path) -> None:
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        self.socket_path = Path(socket_path)
        state = (json.loads(self.state_path.read_text(encoding="utf-8"))
                 if self.state_path.exists() else None)
        self.env = MarketEnv(market, state)
        self._lock = threading.Lock()
        self._server: Optional[socketserver.ThreadingUnixStreamServer] = None
        self._thread: Optional[threading.Thread] = None

    def handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        cmd = request.get("cmd")
        args = request.get("args") or {}
        with self._lock:
            try:
                if cmd == "status":
                    out = self.env.status()
                elif cmd == "chart":
                    out = self.env.chart(ticker=args.get("ticker"))
                elif cmd == "intraday":
                    out = self.env.intraday(day=args.get("day"), ticker=args.get("ticker"))
                elif cmd == "portfolio":
                    out = self.env.portfolio()
                elif cmd == "pick":
                    out = self.env.pick(str(args.get("ticker", "")), str(args.get("reason", "")))
                elif cmd == "reset":
                    out = self.env.reset()
                else:
                    raise EnvError(f"unknown command {cmd!r}")
                response = {"ok": True, "output": out}
            except EnvError as error:
                response = {"ok": False, "error": str(error)}
            if response["ok"] and cmd in _MUTATING:
                self._save()
            self._log(cmd, args, response)
        return response

    def _save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.env.to_state()), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _log(self, cmd: Any, args: Dict[str, Any], response: Dict[str, Any]) -> None:
        summary = response.get("output") or response.get("error") or ""
        entry = {"t": time.time(), "cmd": cmd, "args": args, "ok": response["ok"],
                 "summary": summary[:200]}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def start(self) -> None:
        if self.socket_path.exists():
            self.socket_path.unlink()
        outer = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                line = self.rfile.readline()
                try:
                    request = json.loads(line)
                except json.JSONDecodeError:
                    response = {"ok": False, "error": "malformed request"}
                else:
                    response = outer.handle(request)
                self.wfile.write((json.dumps(response) + "\n").encode("utf-8"))

        self._server = socketserver.ThreadingUnixStreamServer(str(self.socket_path), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self.socket_path.exists():
            self.socket_path.unlink()


def write_wrapper(path: Path, python: str, src_dir: Path, socket_path: Path) -> None:
    """The `cfp-market` the agent finds on its PATH."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/sh\n"
        f"export PYTHONPATH='{src_dir}'\n"
        f"export CFP_MARKET_SOCKET='{socket_path}'\n"
        f"exec '{python}' -m conv_finre_plus.simulation.client \"$@\"\n",
        encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
