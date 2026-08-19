import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.tables import (
    pairwise_model_tests,
    summarise_by_model,
    write_table,
)


def _scored(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for model, level in (("good", 0.9), ("mid", 0.7), ("bad", 0.4)):
        for user in range(10):
            for step in range(1, 6):
                rows.append({
                    "model": model, "user_id": f"u{user}", "step": step,
                    "perm_valid": True,
                    "uNDCG": level + rng.normal(0, 0.02),
                    "NUR": 1 - level + rng.normal(0, 0.02),
                })
    return pd.DataFrame(rows)


def test_summary_has_one_row_per_model():
    summary = summarise_by_model(_scored(), metrics=["uNDCG", "NUR"])
    assert len(summary) == 3
    assert set(summary["model"]) == {"good", "mid", "bad"}


def test_summary_reports_clustered_intervals():
    summary = summarise_by_model(_scored(), metrics=["uNDCG"])
    for column in ("uNDCG_mean", "uNDCG_lo", "uNDCG_hi", "valid_rate", "n_users"):
        assert column in summary.columns
    row = summary.iloc[0]
    assert row["uNDCG_lo"] <= row["uNDCG_mean"] <= row["uNDCG_hi"]


def test_summary_orders_by_the_first_metric():
    assert list(summarise_by_model(_scored(), metrics=["uNDCG"])["model"]) == \
           ["good", "mid", "bad"]


def test_summary_orders_regret_ascending():
    """NUR is lower-is-better, so the best model must come first."""
    assert list(summarise_by_model(_scored(), metrics=["NUR"])["model"])[0] == "good"


def test_summary_reports_the_valid_rate():
    scored = _scored()
    scored.loc[scored.index[:10], "perm_valid"] = False
    assert summarise_by_model(scored, metrics=["uNDCG"])["valid_rate"].min() < 1.0


def test_pairwise_tests_cover_every_pair():
    result = pairwise_model_tests(_scored(), metric="uNDCG")
    assert len(result) == 3
    for column in ("model_a", "model_b", "mean_diff", "p_value",
                   "q_value", "cohens_d", "significant"):
        assert column in result.columns


def test_pairwise_tests_detect_a_real_difference():
    result = pairwise_model_tests(_scored(), metric="uNDCG")
    row = result[(result["model_a"] == "bad") & (result["model_b"] == "good")].iloc[0]
    assert row["p_value"] < 0.05
    assert abs(row["cohens_d"]) > 1.0


def test_q_values_are_at_least_the_p_values():
    result = pairwise_model_tests(_scored(), metric="uNDCG")
    assert (result["q_value"] >= result["p_value"] - 1e-12).all()


def test_write_table_emits_csv_and_latex(tmp_path):
    summary = summarise_by_model(_scored(), metrics=["uNDCG"])
    write_table(summary, tmp_path / "summary.csv", caption="Test", label="tab:test")
    assert (tmp_path / "summary.csv").exists()
    latex = (tmp_path / "summary.tex").read_text()
    assert "\\begin{tabular}" in latex
    assert "tab:test" in latex
