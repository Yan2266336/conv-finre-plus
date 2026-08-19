import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.counterfactual_analysis import (
    directional_consistency,
    intervention_shift,
    topk_asset_profile,
)
from conv_finre_plus.common.market import build_tape_from_raw_json

RAW = "data/market/multi_assets_20251017.json"


@pytest.fixture(scope="module")
def tape():
    return build_tape_from_raw_json(RAW)


def test_topk_profile_of_the_riskiest_assets(tape):
    snapshot, tickers = tape.snapshot(1), tape.tickers
    risky = sorted(tickers, key=lambda t: snapshot[t].var, reverse=True)
    safe = sorted(tickers, key=lambda t: snapshot[t].var)
    assert topk_asset_profile(risky, snapshot, tickers, k=3)["mean_var"] > \
           topk_asset_profile(safe, snapshot, tickers, k=3)["mean_var"]


def test_topk_profile_reports_every_feature(tape):
    profile = topk_asset_profile(tape.tickers, tape.snapshot(1), tape.tickers, k=3)
    for key in ("mean_mu", "mean_var", "mean_vol", "mean_mdd", "risk_score"):
        assert key in profile


def test_topk_profile_of_an_empty_ranking(tape):
    assert np.isnan(topk_asset_profile([], tape.snapshot(1), tape.tickers, 3)["mean_var"])


def _frame(tape, ranking_fn, model="m1", n_steps=3):
    return pd.DataFrame([
        {"model": model, "user_id": "u0", "step": step, "perm_valid": True,
         "final_rank": ranking_fn(tape.snapshot(step), tape.tickers)}
        for step in range(1, n_steps + 1)
    ])


def test_intervention_shift_detects_a_move_toward_risk(tape):
    safe = _frame(tape, lambda s, t: sorted(t, key=lambda x: s[x].var))
    risky = _frame(tape, lambda s, t: sorted(t, key=lambda x: s[x].var, reverse=True))
    shifts = intervention_shift(safe, risky, tape, k=3)
    assert len(shifts) == 3
    assert (shifts["risk_shift"] > 0).all()
    assert (shifts["delta_mean_var"] > 0).all()


def test_intervention_shift_of_identical_rankings_is_zero(tape):
    frame = _frame(tape, lambda s, t: list(t))
    shifts = intervention_shift(frame, frame.copy(), tape, k=3)
    assert (shifts["risk_shift"].abs() < 1e-12).all()


def test_intervention_shift_skips_invalid_rows(tape):
    good = _frame(tape, lambda s, t: list(t))
    bad = good.copy()
    bad.loc[0, "perm_valid"] = False
    bad.at[0, "final_rank"] = None
    assert len(intervention_shift(good, bad, tape, k=3)) == 2


def test_directional_consistency_of_a_perfectly_consistent_model():
    shifts = pd.DataFrame({"model": ["m1"] * 10, "user_id": ["u0"] * 10,
                           "step": range(1, 11), "risk_shift": [0.5] * 10})
    row = directional_consistency(shifts, "vol_tol_up").iloc[0]
    assert row["consistency_rate"] == pytest.approx(1.0)
    assert row["expected_direction"] == 1
    assert row["p_value"] < 0.01


def test_directional_consistency_of_a_backwards_model():
    shifts = pd.DataFrame({"model": ["m1"] * 10, "user_id": ["u0"] * 10,
                           "step": range(1, 11), "risk_shift": [-0.5] * 10})
    assert directional_consistency(shifts, "vol_tol_up").iloc[0][
        "consistency_rate"] == pytest.approx(0.0)


def test_directional_consistency_flips_with_the_expected_direction():
    shifts = pd.DataFrame({"model": ["m1"] * 10, "user_id": ["u0"] * 10,
                           "step": range(1, 11), "risk_shift": [-0.5] * 10})
    row = directional_consistency(shifts, "vol_tol_down").iloc[0]
    assert row["expected_direction"] == -1
    assert row["consistency_rate"] == pytest.approx(1.0)


def test_directional_consistency_ignores_zero_shifts():
    shifts = pd.DataFrame({"model": ["m1"] * 4, "user_id": ["u0"] * 4,
                           "step": range(1, 5), "risk_shift": [0.0, 0.0, 0.5, 0.5]})
    result = directional_consistency(shifts, "vol_tol_up").iloc[0]
    assert result["n_pairs"] == 2
    assert result["n_ties"] == 2


def test_directional_consistency_covers_every_model():
    shifts = pd.DataFrame({
        "model": ["m1"] * 5 + ["m2"] * 5, "user_id": ["u0"] * 10,
        "step": list(range(1, 6)) * 2, "risk_shift": [0.5] * 5 + [-0.5] * 5})
    result = directional_consistency(shifts, "vol_tol_up")
    assert set(result["model"]) == {"m1", "m2"}
    assert result[result["model"] == "m1"]["consistency_rate"].iloc[0] == 1.0
    assert result[result["model"] == "m2"]["consistency_rate"].iloc[0] == 0.0


def test_directional_consistency_rejects_an_unknown_intervention():
    shifts = pd.DataFrame({"model": ["m1"], "user_id": ["u0"], "step": [1],
                           "risk_shift": [0.5]})
    with pytest.raises(ValueError, match="unknown intervention"):
        directional_consistency(shifts, "make_them_rich")
