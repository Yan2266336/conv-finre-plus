import json
import math

import pandas as pd
import pytest

from conv_finre_plus.analysis.rq2 import (
    human_from_participants, load_sim_runs, run_metrics, run_rq2, self_consistency,
    switch_after_loss)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.simulation.participants import Participant

TICKERS = ["AAA", "BBB", "CCC"]


def _tape(tmp_path):
    raw = {f"{t}_DAILY_LAST30D": [{"date": f"2025-08-{d + 1:02d}",
                                   "close": 100 + 5 * i + d * (1 + i) + (d % 3) * (i - 1)}
                                  for d in range(30)]
           for i, t in enumerate(TICKERS)}
    path = tmp_path / "daily.json"
    path.write_text(json.dumps(raw))
    return build_tape_from_raw_json(path, n_steps=23)


def _people():
    a = [TICKERS[s % 3] for s in range(23)]
    b = [TICKERS[0]] * 12 + [TICKERS[1]] * 11
    c = [TICKERS[(s // 4) % 3] for s in range(23)]
    rets = [0.01 if s % 2 else -0.01 for s in range(23)]
    return [Participant(f"User_{i}", [], [{"step": s + 1, "asset": ch[s], "ret": rets[s]}
                                          for s in range(23)])
            for i, ch in enumerate((a, b, c))]


def _write_run(root, harness, user, run, choices, status="complete"):
    ep = root / harness / user / f"run_{run}"
    ep.mkdir(parents=True)
    (ep / "episode_meta.json").write_text(json.dumps(
        {"harness": harness, "user_id": user, "run_idx": run, "status": status}))
    if status == "complete":
        sel = [{"step": s + 1, "asset": c, "ret": 0.01 if s % 3 else -0.02, "reason": "r"}
               for s, c in enumerate(choices)]
        (ep / "trajectory.json").write_text(json.dumps({"selections": sel}))


def test_switch_after_loss():
    choices = ["A", "B", "B", "C", "C"]
    rets = [-0.02, 0.01, -0.03, 0.02, 0.0]
    assert switch_after_loss(choices, rets) < 0
    assert math.isnan(switch_after_loss(["A"] * 5, rets))


def test_load_and_metrics(tmp_path):
    people = _people()
    human = human_from_participants(people)
    _write_run(tmp_path, "h1", "User_0", 0, human["User_0"]["choices"])
    _write_run(tmp_path, "h1", "User_0", 1, ["AAA"] * 23)
    _write_run(tmp_path, "h1", "User_1", 0, [], status="failed")
    runs = load_sim_runs(tmp_path)
    assert list(runs["status"]) == ["complete", "complete", "failed"]
    per_run = run_metrics(human, runs)
    exact = per_run[(per_run.user_id == "User_0") & (per_run.run_idx == 0)].iloc[0]
    assert exact["choice_accuracy"] == 1.0 and exact["js_divergence"] == pytest.approx(0.0)
    cons = self_consistency(runs)
    row = cons[(cons.harness == "h1") & (cons.user_id == "User_0")].iloc[0]
    assert 0 <= row["self_consistency"] <= 1


def test_run_rq2_end_to_end(tmp_path):
    tape = _tape(tmp_path)
    people = _people()
    human = human_from_participants(people)
    sim_root = tmp_path / "sim"
    for h in ("h1", "h2"):
        for u in human:
            for r in range(2):
                ch = human[u]["choices"] if h == "h1" else list(reversed(human[u]["choices"]))
                _write_run(sim_root, h, u, r, ch)
    tables = run_rq2(tape, people, sim_root)
    main = tables["main"].set_index("harness")
    assert main.loc["h1", "choice_accuracy"] == pytest.approx(1.0)
    assert main.loc["h2", "choice_accuracy"] < 1.0
    for col in ("js_divergence", "param_mae_free", "switch_rate_gap", "diversity_ratio",
                "self_consistency", "n_users", "n_complete_runs"):
        assert col in main.columns
    assert set(tables) >= {"main", "retention", "per_run", "per_user", "preference",
                           "diversity", "bias", "baselines", "self_consistency", "pairwise"}
    assert set(tables["pairwise"]["metric"]) >= {"choice_accuracy"}
