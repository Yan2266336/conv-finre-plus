import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conv_finre_plus.simulation import client
from conv_finre_plus.simulation.server import EnvServer, short_socket_dir, write_wrapper
from sim_fixtures import make_market

SRC = Path(__file__).resolve().parents[1] / "src"
_SOCKET_DIRS = []


@pytest.fixture(autouse=True)
def _remove_socket_dirs():
    """short_socket_dir() lives outside tmp_path (socket paths must be short)."""
    yield
    while _SOCKET_DIRS:
        shutil.rmtree(_SOCKET_DIRS.pop(), ignore_errors=True)


def _socket_dir():
    d = short_socket_dir()
    _SOCKET_DIRS.append(d)
    return d


def _server(tmp_path, name="ep"):
    d = tmp_path / name
    d.mkdir()
    sock = _socket_dir() / "env.sock"
    return EnvServer(make_market(), d / "state.json", d / "env_log.jsonl", sock), d, sock


def test_handle_dispatch_and_persistence(tmp_path):
    server, d, _ = _server(tmp_path)
    assert server.handle({"cmd": "status"})["ok"]
    bad = server.handle({"cmd": "pick", "args": {"ticker": "Tesla", "reason": "x"}})
    assert not bad["ok"] and "unknown ticker" in bad["error"]
    assert not (d / "state.json").exists()
    good = server.handle({"cmd": "pick", "args": {"ticker": "Ticker 1", "reason": "x"}})
    assert good["ok"]
    state = json.loads((d / "state.json").read_text())
    assert len(state["picks"]) == 1
    log = [json.loads(l) for l in (d / "env_log.jsonl").read_text().splitlines()]
    assert [e["cmd"] for e in log] == ["status", "pick", "pick"]
    assert server.handle({"cmd": "nope"})["ok"] is False


def test_restart_resumes_state(tmp_path):
    server, d, sock = _server(tmp_path)
    server.handle({"cmd": "pick", "args": {"ticker": "2", "reason": "x"}})
    again = EnvServer(make_market(), d / "state.json", d / "env_log.jsonl", sock)
    assert len(again.env.picks) == 1


def test_socket_round_trip_and_isolation(tmp_path):
    a, _, sock_a = _server(tmp_path, "a")
    b, _, sock_b = _server(tmp_path, "b")
    assert len(str(sock_a)) < 100
    a.start(); b.start()
    try:
        assert client.request(sock_a, "pick", {"ticker": "1", "reason": "x"})["ok"]
        assert len(a.env.picks) == 1 and len(b.env.picks) == 0
        assert "Day 7/30" in client.request(sock_b, "status", {})["output"]
    finally:
        a.stop(); b.stop()


def test_wrapper_cli(tmp_path):
    server, d, sock = _server(tmp_path)
    wrapper = d / "bin" / "cfp-market"
    write_wrapper(wrapper, sys.executable, SRC, sock)
    server.start()
    try:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
        out = subprocess.run([str(wrapper), "pick", "Ticker", "3", "--reason", "up"],
                             capture_output=True, text=True, env=env)
        assert out.returncode == 0, out.stderr
        assert "Pick 1: Ticker 3" in out.stdout
        refused = subprocess.run([str(wrapper), "intraday", "--day", "9"],
                                 capture_output=True, text=True, env=env)
        assert refused.returncode == 1 and "not visible" in refused.stderr
    finally:
        server.stop()
    down = subprocess.run([str(wrapper), "status"], capture_output=True, text=True)
    assert down.returncode == 2 and "not running" in down.stderr


def test_client_unreachable_socket_exits_2(tmp_path, monkeypatch, capsys):
    """F4: a socket path the client cannot use (here one whose parent is a
    regular file, giving ENOTDIR) is reported, not raised."""
    parent = tmp_path / "plain_file"
    parent.write_text("")
    monkeypatch.setenv("CFP_MARKET_SOCKET", str(parent / "env.sock"))
    assert client.main(["status"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("cfp-market: cannot reach the platform (ENOTDIR)")
