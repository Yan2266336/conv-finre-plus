"""Stands in for a harness: calls cfp-market the way an agent would.

FAKE_PICKS_PER_CALL  how many picks to make in this call (default 23)
FAKE_MODE            ok | rate_limit_once | reset_then_quit
FAKE_MARKER          file used by rate_limit_once to remember it fired
"""
import json
import os
import subprocess
import sys


def cfp(*args):
    return subprocess.run(["cfp-market", *args], capture_output=True, text=True)


def main() -> int:
    prompt, session = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
    mode = os.environ.get("FAKE_MODE", "ok")
    marker = os.environ.get("FAKE_MARKER", "")
    if mode == "rate_limit_once" and marker and not os.path.exists(marker):
        open(marker, "w").close()
        print("Error: usage limit reached", file=sys.stderr)
        return 1
    if mode == "reset_then_quit" and not prompt.startswith("Please continue"):
        cfp("pick", "Ticker 1", "--reason", "first try")
        cfp("reset")
        print(json.dumps({"session_id": session, "result": "stopped"}))
        return 0
    for _ in range(int(os.environ.get("FAKE_PICKS_PER_CALL", "23"))):
        if "complete" in cfp("status").stdout:
            break
        cfp("pick", "Ticker 2", "--reason", "it rose")
    print(json.dumps({"session_id": session, "result": "done"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
