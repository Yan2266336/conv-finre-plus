import numpy as np
import pytest

from conv_finre_plus.common.market import (
    build_tape_from_raw_json,
    cross_sectional_zscore,
    max_drawdown,
)

RAW = "data/market/multi_assets_20251017.json"


def test_max_drawdown_of_monotonic_rise_is_zero():
    assert max_drawdown([1.0, 2.0, 3.0]) == pytest.approx(0.0)


def test_max_drawdown_uses_peak_to_trough():
    assert max_drawdown([5.0, 10.0, 6.0, 8.0]) == pytest.approx(0.4)


def test_max_drawdown_of_short_series_is_zero():
    assert max_drawdown([]) == 0.0
    assert max_drawdown([3.0]) == 0.0


def test_cross_sectional_zscore_is_standardised():
    z = cross_sectional_zscore(np.array([1.0, 2.0, 3.0, 4.0]))
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std() == pytest.approx(1.0)


def test_cross_sectional_zscore_handles_constant_input():
    z = cross_sectional_zscore(np.array([2.0, 2.0, 2.0]))
    assert np.allclose(z, 0.0)


def test_tape_has_expected_shape():
    tape = build_tape_from_raw_json(RAW)
    assert tape.n_steps == 23
    assert len(tape.tickers) == 10
    assert tape.tickers == sorted(tape.tickers)
    assert tape.tape_id.startswith("sha256:")


def test_snapshot_matches_legacy_reference_values():
    """Step 1 AMZN values must reproduce evaluation/conv_finre_eval_10users.jsonl."""
    tape = build_tape_from_raw_json(RAW)
    amzn = tape.snapshot(1)["AMZN"]
    assert len(amzn.price_trend) == 7
    assert amzn.mu == pytest.approx(0.00646406, rel=1e-5)
    assert amzn.var == pytest.approx(0.000136391, rel=1e-5)
    assert amzn.mdd == pytest.approx(0.0082015, rel=1e-5)
    assert amzn.ret_7d == pytest.approx(0.0390, abs=1e-4)
    assert amzn.current_price == pytest.approx(230.98, abs=0.01)
    assert tape.date_of(1) == "2025-08-15"


def test_snapshot_rejects_out_of_range_step():
    tape = build_tape_from_raw_json(RAW)
    with pytest.raises(KeyError):
        tape.snapshot(24)


def test_tape_id_is_deterministic():
    assert build_tape_from_raw_json(RAW).tape_id == build_tape_from_raw_json(RAW).tape_id
