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

from participants import real_name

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
    report = identification_report(trajectories[real_name("User_0")], sign="constrained")
    assert report["lambda"] == pytest.approx(0.2282, abs=0.02)
    assert report["hit_rate"] == pytest.approx(0.5652, abs=0.01)
    assert report["degenerate"] is False


def test_report_flags_the_degenerate_user(trajectories):
    """User_9's constrained MLE sits exactly at the corner (spec §2.2)."""
    report = identification_report(trajectories[real_name("User_9")], sign="constrained")
    assert report["degenerate"] is True
    assert report["d_nll"] == pytest.approx(0.0, abs=1e-6)
    assert report["lr_pvalue"] == pytest.approx(1.0, abs=1e-6)
    assert report["pseudo_r2"] < 0


def test_free_sign_rescues_the_degenerate_user(trajectories):
    report = identification_report(trajectories[real_name("User_9")], sign="free")
    assert report["degenerate"] is False
    assert report["d_nll"] > 10.0
    assert report["lr_pvalue"] < 0.01


def test_the_constrained_sign_degenerates_and_the_free_sign_does_not(trajectories):
    # Spec §2.2-2.3. The finding is the contrast, not the count: pinning an
    # exact number would fail every time the cohort grows, which says nothing
    # about whether the effect is still there. On the 42-user cohort this is
    # 14 of 42 constrained and 0 free.
    frame = cohort_identification(trajectories, sign="constrained")
    assert len(frame) == len(trajectories)
    degenerate = int(frame["degenerate"].sum())
    assert 0 < degenerate < len(frame), "some users pin at the boundary"
    assert int(cohort_identification(trajectories, sign="free")
               ["degenerate"].sum()) == 0


def test_cross_user_separation_improves_under_free_sign(trajectories):
    constrained = {u: fit_map(t, sign="constrained") for u, t in trajectories.items()}
    free = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
    a = cross_user_separation(trajectories, constrained)
    b = cross_user_separation(trajectories, free)
    assert b["diagonal_best_rate"] > a["diagonal_best_rate"]
    assert b["diagonal_best_rate"] == pytest.approx(1.0)


def test_the_free_sign_makes_labels_more_discriminative(tape, trajectories):
    constrained = {u: fit_map(t, sign="constrained") for u, t in trajectories.items()}
    free = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
    a = label_discriminativeness(tape, tape.tickers, constrained)
    b = label_discriminativeness(tape, tape.tickers, free)
    # Constrained labels are near-identical across users (0.906 on the
    # 10-user cohort, 0.818 on 42); the free sign pulls them apart.
    assert a["mean_cross_user_tau"] > 0.75
    assert b["mean_cross_user_tau"] < 0.55
    # Distinct top-1 labels per step grows with the cohort, so what is pinned
    # is the ordering: the free sign separates users the constrained one
    # collapses. On 42 users this is 2.35 constrained against a higher free.
    assert b["mean_distinct_top1"] > a["mean_distinct_top1"] > 1.0


def test_prefix_convergence_grows_with_evidence(trajectories):
    frame = prefix_convergence(trajectories[real_name("User_0")], sign="free",
                               steps=[1, 5, 10, 23])
    assert list(frame["step"]) == [1, 5, 10, 23]
    assert list(frame["n_evidence"]) == [0, 4, 9, 22]
    for column in ("lambda", "gamma", "param_delta", "heldout_logprob"):
        assert column in frame.columns


def test_prefix_convergence_first_row_has_no_delta(trajectories):
    frame = prefix_convergence(trajectories[real_name("User_0")], sign="free", steps=[1, 2, 3])
    assert np.isnan(frame["param_delta"].iloc[0])
    assert not np.isnan(frame["param_delta"].iloc[1])
