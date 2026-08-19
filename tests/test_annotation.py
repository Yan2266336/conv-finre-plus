import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.annotation import (
    analyse_returned_annotations,
    build_blind_packet,
    icc_two_way,
    krippendorff_alpha,
    write_packet,
)


def _pairs(n=10):
    return [
        {"conversation_id": f"c{i}", "user_id": f"u{i%3}", "step": i,
         "single_agent_text": f"single {i}", "multi_agent_text": f"multi {i}"}
        for i in range(n)
    ]


def test_packet_has_two_rows_per_pair():
    packet = build_blind_packet(_pairs(10), n_samples=5, seed=0)
    assert len(packet) == 10
    assert packet["conversation_id"].nunique() == 5


def test_packet_hides_the_arm_from_the_rater():
    packet = build_blind_packet(_pairs(10), n_samples=5, seed=0)
    assert "arm" not in packet.columns
    assert "blind_id" in packet.columns
    assert packet["blind_id"].is_unique


def test_packet_key_recovers_the_arm():
    packet = build_blind_packet(_pairs(10), n_samples=5, seed=0)
    key = packet.attrs["key"]
    assert set(key["arm"]) == {"single_agent", "multi_agent"}
    assert len(key) == len(packet)


def test_packet_is_deterministic():
    a = build_blind_packet(_pairs(10), n_samples=5, seed=1)
    b = build_blind_packet(_pairs(10), n_samples=5, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_packet_order_is_shuffled():
    packet = build_blind_packet(_pairs(20), n_samples=20, seed=2)
    arms = packet.attrs["key"].set_index("blind_id").loc[packet["blind_id"], "arm"]
    assert list(arms[:4]) != ["single_agent", "multi_agent"] * 2


def test_packet_caps_at_the_available_pairs():
    assert build_blind_packet(_pairs(3), n_samples=60, seed=0).shape[0] == 6


def test_write_packet_emits_both_files(tmp_path):
    packet = build_blind_packet(_pairs(6), n_samples=3, seed=0)
    write_packet(packet, tmp_path / "packet.csv")
    assert (tmp_path / "packet.csv").exists()
    assert (tmp_path / "packet_key.csv").exists()
    assert "arm" not in pd.read_csv(tmp_path / "packet.csv").columns


def test_krippendorff_alpha_of_perfect_agreement_is_one():
    assert krippendorff_alpha(
        np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5]], dtype=float)) == pytest.approx(1.0)


def test_krippendorff_alpha_of_no_agreement_is_low():
    assert krippendorff_alpha(
        np.array([[1, 5, 3], [5, 1, 3], [3, 3, 3]], dtype=float)) < 0.5


def test_krippendorff_alpha_handles_missing_values():
    ratings = np.array([[1, 1, np.nan], [3, np.nan, 3], [5, 5, 5]], dtype=float)
    assert not np.isnan(krippendorff_alpha(ratings))


def test_icc_of_perfect_agreement_is_one():
    assert icc_two_way(
        np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5]], dtype=float)) == \
        pytest.approx(1.0, abs=1e-6)


def test_analyse_returned_annotations_reports_agreement_and_the_paired_test():
    rows = []
    for i in range(12):
        for rater in range(3):
            rows.append({"blind_id": f"b{i}", "rater": rater, "user_id": f"u{i%4}",
                         "arm": "multi_agent" if i % 2 else "single_agent",
                         "dimension": "factuality", "score": 4 + (i % 2)})
    result = analyse_returned_annotations(pd.DataFrame(rows))
    assert "factuality" in result
    entry = result["factuality"]
    for key in ("krippendorff_alpha", "icc", "mean_single_agent",
                "mean_multi_agent", "mean_diff", "p_value"):
        assert key in entry
    assert entry["mean_multi_agent"] > entry["mean_single_agent"]
