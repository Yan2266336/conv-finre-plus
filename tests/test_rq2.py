import json
import math

import pandas as pd
import pytest

from conv_finre_plus.analysis import rq2
from conv_finre_plus.analysis.rq2 import (
    covariates, human_from_participants, load_sim_runs, preference_tables, run_metrics,
    run_rq2, self_consistency, switch_after_loss)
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


def test_bias_table_one_row_per_test_plus_variance_row(tmp_path):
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
    bias = tables["bias"]
    assert "q_bh" in bias.columns
    for harness in ("h1", "h2"):
        block = bias[bias.harness == harness]
        assert set(block["test"]) == {"excess_rationality", "excess_risk_aversion",
                                      "excess_momentum", "reduced_between_user_variance"}
        assert len(block) == 4
        real = block[block.test != "reduced_between_user_variance"]
        assert (real["n_users"] == len(people)).all()
        variance_row = block[block.test == "reduced_between_user_variance"].iloc[0]
        assert math.isnan(variance_row["p_value"]) and math.isnan(variance_row["q_bh"])


def test_preference_param_mae_is_mean_of_per_run_errors(monkeypatch):
    """Two runs whose fits are wrong in opposite directions must not cancel out:
    averaging the fitted parameters first (the old behaviour) would give 0
    error here, but averaging each run's own error gives 0.5."""
    human = {"User_0": {"choices": "human", "rets": [0.0]}}
    runs = pd.DataFrame([
        {"harness": "h1", "user_id": "User_0", "run_idx": 0, "status": "complete",
         "choices": "run0", "rets": None, "reasons": None},
        {"harness": "h1", "user_id": "User_0", "run_idx": 1, "status": "complete",
         "choices": "run1", "rets": None, "reasons": None},
    ])
    fits = {"human": (0.0, 0.0), "run0": (1.0, 0.0), "run1": (-1.0, 0.0)}

    def fake_fit_params(tape, choices, sign):
        return fits[choices]

    monkeypatch.setattr(rq2, "fit_params", fake_fit_params)

    pref_user, _, _ = preference_tables(None, human, runs)
    row = pref_user[(pref_user.sign == "free") & (pref_user.user_id == "User_0")].iloc[0]

    # Per-run MAE: run0 -> 0.5, run1 -> 0.5 -> mean 0.5.
    assert row["param_mae"] == pytest.approx(0.5)
    # The (wrong) average-parameters-first route would give lambda_sim == 0
    # and therefore param_mae == 0; guard against that regression explicitly.
    assert row["lambda_sim"] == pytest.approx(0.0)
    assert row["param_mae"] != pytest.approx(abs(row["lambda_sim"] - 0.0) / 2)


def test_unknown_user_id_is_counted_in_retention_not_raised(tmp_path):
    tape = _tape(tmp_path)
    people = _people()
    human = human_from_participants(people)
    sim_root = tmp_path / "sim"
    for u in human:
        _write_run(sim_root, "h1", u, 0, human[u]["choices"])
    _write_run(sim_root, "h1", "User_99", 0, human["User_0"]["choices"])

    tables = run_rq2(tape, people, sim_root)
    retention = tables["retention"]
    row = retention[(retention.harness == "h1") & (retention.status == "unknown_user")]
    assert len(row) == 1
    assert int(row["n"].iloc[0]) == 1
    # The unknown user must not appear in any per-user metric table.
    assert "User_99" not in set(tables["per_user"]["user_id"])
    # F11: and it is not also counted as complete.
    complete = retention[(retention.harness == "h1") & (retention.status == "complete")]
    assert int(complete["n"].iloc[0]) == len(human)
    assert int(tables["main"].set_index("harness").loc["h1", "n_complete_runs"]) == len(human)


def test_main_table_counts_users_per_ci_column_and_drops_drawdown_corr(tmp_path):
    """F12/F13."""
    tape = _tape(tmp_path)
    people = _people()
    human = human_from_participants(people)
    sim_root = tmp_path / "sim"
    for u in human:
        _write_run(sim_root, "h1", u, 0, human[u]["choices"])
    tables = run_rq2(tape, people, sim_root)
    assert "drawdown_response_corr" not in tables["per_run"].columns
    main = tables["main"].set_index("harness")
    for col in ("choice_accuracy", "js_divergence", "switch_rate_gap", "dtw_distance",
                "loss_switch_gap", "param_mae_free"):
        assert f"{col}_n" in main.columns, col
    assert int(main.loc["h1", "choice_accuracy_n"]) == len(human)
    # switch-after-loss is undefined for users whose picks never switch
    finite = tables["per_user"]["loss_switch_gap"].notna().sum()
    assert int(main.loc["h1", "loss_switch_gap_n"]) == int(finite)


def test_rq2_report_lines_format_a_real_main_table(tmp_path):
    """F15: the runner's RQ2 report section on a real run_rq2 main table."""
    from conv_finre_plus.analysis.runner import rq2_report_lines

    tape = _tape(tmp_path)
    people = _people()
    human = human_from_participants(people)
    sim_root = tmp_path / "sim"
    for h in ("h1", "h2"):
        for u in human:
            ch = human[u]["choices"] if h == "h1" else list(reversed(human[u]["choices"]))
            _write_run(sim_root, h, u, 0, ch)
    _write_run(sim_root, "h3", "User_0", 0, [], status="failed")
    lines = rq2_report_lines(run_rq2(tape, people, sim_root)["main"])
    assert lines[0] == "## RQ2 agentic-user fidelity" and lines[-1] == ""
    body = [l for l in lines if l.startswith("- ")]
    assert len(body) == 2 and body[0].startswith("- h1: choice accuracy 1.000 [")
    assert "(3 users, 3 runs)" in body[0]


def test_covariates_missing_or_nan_experience_is_unknown(tmp_path):
    tape = _tape(tmp_path)
    people = _people()
    human = human_from_participants(people)
    human_params = {u: {"free": (0.1, 0.2), "constrained": (0.1, 0.2)} for u in human}
    encoded = pd.DataFrame({"investment_experience": [0.9, float("nan")]}, index=[0, 1])

    cov = covariates(tape, human, human_params, encoded)
    levels = cov.set_index("user")["experience_level"]
    assert levels["User_0"] == "experienced"
    assert levels["User_1"] == "unknown"
    assert levels["User_2"] == "unknown"


def test_bad_steps_run_is_excluded_and_counted_in_retention(tmp_path):
    tape = _tape(tmp_path)
    people = _people()
    human = human_from_participants(people)
    sim_root = tmp_path / "sim"
    for u in human:
        _write_run(sim_root, "h1", u, 0, human[u]["choices"])

    ep = sim_root / "h1" / "User_0" / "run_1"
    ep.mkdir(parents=True)
    (ep / "episode_meta.json").write_text(json.dumps(
        {"harness": "h1", "user_id": "User_0", "run_idx": 1, "status": "complete"}))
    bad_sel = [{"step": s + 1, "asset": "AAA", "ret": 0.0} for s in range(22)]
    (ep / "trajectory.json").write_text(json.dumps({"selections": bad_sel}))

    runs = load_sim_runs(sim_root)
    bad_row = runs[(runs.harness == "h1") & (runs.user_id == "User_0") & (runs.run_idx == 1)].iloc[0]
    assert bad_row["status"] == "bad_steps"
    assert bad_row["choices"] is None

    tables = run_rq2(tape, people, sim_root)
    retention = tables["retention"]
    counted = retention[(retention.harness == "h1") & (retention.status == "bad_steps")]
    assert len(counted) == 1 and int(counted["n"].iloc[0]) == 1
    per_run = tables["per_run"]
    assert not ((per_run.harness == "h1") & (per_run.user_id == "User_0")
                & (per_run.run_idx == 1)).any()


def test_human_from_participants_rejects_bad_steps():
    bad = Participant("User_0", [], [{"step": s + 2, "asset": "AAA", "ret": 0.0}
                                     for s in range(23)])
    with pytest.raises(ValueError):
        human_from_participants([bad])
