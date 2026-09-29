"""`cfp-market`: the agent's only window onto the platform."""
from __future__ import annotations

import argparse
import errno
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def request(socket_path: str | Path, cmd: str, args: Dict[str, Any]) -> Dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(socket_path))
        conn.sendall((json.dumps({"cmd": cmd, "args": args}) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cfp-market",
                                     description="Operate the stock selection platform.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="which day it is and how many selections remain")
    chart = sub.add_parser("chart", help="daily view of the days shown so far")
    chart.add_argument("--ticker", help="show one stock, e.g. --ticker 3")
    intraday = sub.add_parser("intraday", help="minute-level view of one day")
    intraday.add_argument("--day", type=int, help="a day already shown (default: the latest)")
    intraday.add_argument("--ticker", help="show one stock, e.g. --ticker 3")
    sub.add_parser("portfolio", help="your selections, their returns and your portfolio")
    pick = sub.add_parser("pick", help="confirm a stock and move to the next day")
    pick.add_argument("ticker", nargs="+", help='e.g. "Ticker 3"')
    pick.add_argument("--reason", required=True, help="one sentence on why")
    sub.add_parser("reset", help="clear your selections and start over from Day 7")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    ns = _parser().parse_args(argv)
    socket_path = os.environ.get("CFP_MARKET_SOCKET")
    args: Dict[str, Any] = {}
    if ns.cmd in ("chart", "intraday") and ns.ticker:
        args["ticker"] = ns.ticker
    if ns.cmd == "intraday" and ns.day is not None:
        args["day"] = ns.day
    if ns.cmd == "pick":
        args = {"ticker": " ".join(ns.ticker), "reason": ns.reason}
    if not socket_path:
        print("cfp-market: the platform is not running (no socket configured)", file=sys.stderr)
        return 2
    try:
        response = request(socket_path, ns.cmd, args)
    except (FileNotFoundError, ConnectionRefusedError):
        print("cfp-market: the platform is not running", file=sys.stderr)
        return 2
    except OSError as exc:  # e.g. a sandbox that forbids the socket
        name = errno.errorcode.get(exc.errno or 0, type(exc).__name__)
        print(f"cfp-market: cannot reach the platform ({name})", file=sys.stderr)
        return 2
    if response.get("ok"):
        print(response["output"])
        return 0
    print(f"cfp-market: {response.get('error')}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
