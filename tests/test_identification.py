import json
import os

import numpy as np
import pytest

from conv_finre_plus.analysis.identification import (
    cohort_identification,
    cross_user_separation,
    identification_report,
    label_discriminativeness,
    prefix_convergence,
)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory, fit_map

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"


@pytest.fixture(scope="module")
def tape():
    return build_tape_from_raw_json(RAW)


@pytest.fixture(scope="module")
def trajectories(tape):
    out = {}
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if fn.startswith("run_summary_"):
            name = fn.rsplit(" - ", 1)[-1].removesuffix(".json")
            with open(os.path.join(TRAJ_DIR, fn), encoding="utf-8") as f:
                out[name] = build_trajectory(
                    tape, json.load(f)["selections"], tape.tickers)
    return out


def test_report_reproduces_the_spec_findings_for_yan_wang(trajectories):
    report = identification_report(trajectories["Yan Wang"], sign="constrained")
    assert report["lambda"] == pytest.approx(0.2282, abs=0.02)
    assert report["hit_rate"] == pytest.approx(0.5652, abs=0.01)
    assert report["degenerate"] is False


def test_report_flags_the_degenerate_user(trajectories):
    """Zhuohan Xie's constrained MLE sits exactly at the corner (spec §2.2)."""
    report = identification_report(trajectories["Zhuohan Xie"], sign="constrained")
    assert report["degenerate"] is True
    assert report["d_nll"] == pytest.approx(0.0, abs=1e-6)
    assert report["lr_pvalue"] == pytest.approx(1.0, abs=1e-6)
    assert report["pseudo_r2"] < 0


def test_free_sign_rescues_the_degenerate_user(trajectories):
    report = identification_report(trajectories["Zhuohan Xie"], sign="free")
    assert report["degenerate"] is False
    assert report["d_nll"] > 10.0
    assert report["lr_pvalue"] < 0.01


def test_cohort_table_matches_the_spec_degeneracy_count(trajectories):
    frame = cohort_identification(trajectories, sign="constrained")
    assert len(frame) == 10
    assert int(frame["degenerate"].sum()) == 5      # spec §2.2
    assert int(cohort_identification(trajectories, sign="free")
               ["degenerate"].sum()) == 0           # spec §2.3


def test_cross_user_separation_improves_under_free_sign(trajectories):
    constrained = {u: fit_map(t, sign="constrained") for u, t in trajectories.items()}
    free = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
    a = cross_user_separation(trajectories, constrained)
    b = cross_user_separation(trajectories, free)
    assert b["diagonal_best_rate"] > a["diagonal_best_rate"]
    assert b["diagonal_best_rate"] == pytest.approx(1.0)


def test_label_discriminativeness_matches_the_spec_numbers(tape, trajectories):
    constrained = {u: fit_map(t, sign="constrained") for u, t in trajectories.items()}
    free = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
    a = label_discriminativeness(tape, tape.tickers, constrained)
    b = label_discriminativeness(tape, tape.tickers, free)
    assert a["mean_cross_user_tau"] == pytest.approx(0.906, abs=0.01)
    assert b["mean_cross_user_tau"] == pytest.approx(0.421, abs=0.01)
    assert a["mean_distinct_top1"] == pytest.approx(1.39, abs=0.05)
    assert b["mean_distinct_top1"] == pytest.approx(2.87, abs=0.05)


def test_prefix_convergence_grows_with_evidence(trajectories):
    frame = prefix_convergence(trajectories["Yan Wang"], sign="free",
                               steps=[1, 5, 10, 23])
    assert list(frame["step"]) == [1, 5, 10, 23]
    assert list(frame["n_evidence"]) == [0, 4, 9, 22]
    for column in ("lambda", "gamma", "param_delta", "heldout_logprob"):
        assert column in frame.columns


def test_prefix_convergence_first_row_has_no_delta(trajectories):
    frame = prefix_convergence(trajectories["Yan Wang"], sign="free", steps=[1, 2, 3])
    assert np.isnan(frame["param_delta"].iloc[0])
    assert not np.isnan(frame["param_delta"].iloc[1])
