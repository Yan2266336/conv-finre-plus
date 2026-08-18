import numpy as np
import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.utility import (
    UTILITY_MODEL_NAMES,
    extract_features,
    utility_scores,
)

RAW = "data/market/multi_assets_20251017.json"


@pytest.fixture(scope="module")
def snap_and_tickers():
    tape = build_tape_from_raw_json(RAW)
    return tape.snapshot(1), tape.tickers


def test_model_names():
    assert UTILITY_MODEL_NAMES == ("primary", "vol", "cvar_semivar")


def test_primary_features_are_standardised(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="primary")
    for arr in (f.gain, f.risk_a, f.risk_b):
        assert arr.shape == (len(tickers),)
        assert arr.mean() == pytest.approx(0.0, abs=1e-9)
        assert arr.std() == pytest.approx(1.0)


def test_unstandardised_primary_matches_raw_snapshot(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="primary", standardize=False)
    assert f.gain[tickers.index("AMZN")] == pytest.approx(snap["AMZN"].mu)
    assert f.risk_a[tickers.index("AMZN")] == pytest.approx(snap["AMZN"].var)
    assert f.risk_b[tickers.index("AMZN")] == pytest.approx(snap["AMZN"].mdd)


def test_vol_model_uses_standard_deviation(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="vol", standardize=False)
    assert f.risk_a[tickers.index("AMZN")] == pytest.approx(snap["AMZN"].vol)


def test_cvar_semivar_risks_are_non_negative(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="cvar_semivar", standardize=False)
    assert np.all(f.risk_a >= 0.0)
    assert np.all(f.risk_b >= 0.0)


def test_unknown_model_raises(snap_and_tickers):
    snap, tickers = snap_and_tickers
    with pytest.raises(ValueError, match="unknown utility model"):
        extract_features(snap, tickers, model="nope")


def test_utility_scores_penalise_risk(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="primary")
    assert np.allclose(utility_scores(f, 0.0, 0.0), f.gain)
    assert np.allclose(utility_scores(f, 1.0, 1.0), f.gain - f.risk_a - f.risk_b)


def test_negative_lambda_rewards_variance(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="primary")
    assert np.allclose(utility_scores(f, -1.0, 0.0), f.gain + f.risk_a)
