import json
import os
import re

import pytest

from conv_finre_plus.analysis.runner import AnalysisRunner
from conv_finre_plus.common.config import load_analysis_config

# An archived harness run, wherever this machine keeps it. Absent is the
# normal case away from the machine it was produced on, and these skip.
HARNESS = os.environ.get("CFP_HARNESS_ROOT", "")
needs_harness = pytest.mark.skipif(
    not os.path.isdir(HARNESS), reason="harness results not available")


def test_rq1_config_runs_without_harness_output(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    manifest = AnalysisRunner(cfg).run()

    assert "rq1" in manifest["rqs_run"]
    root = os.path.join(cfg.output_dir, cfg.run_name)
    assert os.path.exists(os.path.join(root, "report.md"))
    assert os.path.exists(os.path.join(root, "tables", "rq1_cohort_constrained.csv"))
    assert os.path.exists(os.path.join(root, "figures", "rq1_convergence.png"))


def test_rq1_report_states_the_degeneracy_counts(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    AnalysisRunner(cfg).run()
    report = open(os.path.join(cfg.output_dir, cfg.run_name, "report.md")).read()
    # Cohort size is not fixed, so match the shape of the sentence rather
    # than one cohort's numbers -- and require the sign-free count to be zero.
    assert re.search(r"\b[1-9]\d*/(\d+) constrained", report)
    assert re.search(r"\b0/(\d+) sign-free", report)


@needs_harness
def test_rq4_rq5_config_runs_on_real_output(tmp_path):
    cfg = load_analysis_config("configs/analysis/pipeline_smoke.yaml")
    cfg.output_dir = str(tmp_path)
    manifest = AnalysisRunner(cfg).run()

    assert {"rq4", "rq5"} <= set(manifest["rqs_run"])
    root = os.path.join(cfg.output_dir, cfg.run_name)
    for name in ("rq4_summary.csv", "rq4_pairwise.csv", "rq5_history_ablation.csv"):
        assert os.path.exists(os.path.join(root, "tables", name)), name
    assert os.path.exists(os.path.join(root, "figures", "rq4_model_comparison.png"))


@needs_harness
def test_manifest_records_validity_and_the_rq4_condition(tmp_path):
    cfg = load_analysis_config("configs/analysis/pipeline_smoke.yaml")
    cfg.output_dir = str(tmp_path)
    manifest = AnalysisRunner(cfg).run()
    assert manifest["valid_rate_by_model"]["gpt-5.2"] == pytest.approx(1.0)
    assert manifest["valid_rate_by_model"]["gpt2"] == pytest.approx(0.0)
    assert manifest["rq4_condition"] == "full"


@needs_harness
def test_report_flags_metrics_the_labels_cannot_support(tmp_path):
    cfg = load_analysis_config("configs/analysis/pipeline_smoke.yaml")
    cfg.output_dir = str(tmp_path)
    manifest = AnalysisRunner(cfg).run()
    assert set(manifest["unavailable_metrics"]) == {
        "NUR", "PUA", "TopK_EU@1", "TopK_EU@3"}
    report = open(os.path.join(cfg.output_dir, cfg.run_name, "report.md")).read()
    assert "not reported" in report


def test_unknown_rq_is_rejected(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    cfg.rqs = ["rq99"]
    with pytest.raises(ValueError, match="unknown research question"):
        AnalysisRunner(cfg).run()


def test_rq1_writes_the_section_5_5_tables(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    AnalysisRunner(cfg).run()

    tables = os.path.join(cfg.output_dir, cfg.run_name, "tables")
    for name in ("rq1_protocol_comparison.csv", "rq1_protocol_label_agreement.csv",
                 "rq1_stabilisation.csv", "rq1_questionnaire_calibration.csv",
                 "rq1_calibration_bins.csv"):
        assert os.path.exists(os.path.join(tables, name)), name


def test_rq1_report_states_the_calibration_and_stabilisation(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    AnalysisRunner(cfg).run()
    report = open(os.path.join(cfg.output_dir, cfg.run_name, "report.md")).read()
    assert "questionnaire" in report.lower()
    assert "stabilis" in report.lower()


@needs_harness
def test_signal_dependence_config_runs_and_maps_ids(tmp_path):
    cfg = load_analysis_config("configs/analysis/signal_dependence.yaml")
    cfg.output_dir = str(tmp_path)
    manifest = AnalysisRunner(cfg).run()

    assert "signal_dependence" in manifest["rqs_run"]
    # every participant must map onto a harness user id, or evaluated models
    # would silently drop out of the join
    mapped, total = manifest["id_map_coverage"].split("/")
    assert int(total) > 0 and mapped == total, manifest["id_map_coverage"]

    root = os.path.join(cfg.output_dir, cfg.run_name)
    for name in ("signal_dependence.csv", "signal_agreement.csv",
                 "signal_market_profile.csv", "signal_personalisation_curve.csv"):
        assert os.path.exists(os.path.join(root, "tables", name)), name
    for name in ("signal_dependence.png", "personalisation_curve.png"):
        assert os.path.exists(os.path.join(root, "figures", name)), name


@needs_harness
def test_signal_dependence_report_flags_the_momentum_control(tmp_path):
    """The synthetic momentum chaser must be caught by its own diagnostic."""
    cfg = load_analysis_config("configs/analysis/signal_dependence.yaml")
    cfg.output_dir = str(tmp_path)
    AnalysisRunner(cfg).run()

    import pandas as pd
    frame = pd.read_csv(os.path.join(cfg.output_dir, cfg.run_name,
                                     "tables", "signal_dependence.csv"))
    control = frame[frame["model"] == "pure_momentum"].iloc[0]
    assert bool(control["depends_on_momentum"])
    oracle = frame[frame["model"] == "oracle_reference"].iloc[0]
    assert not bool(oracle["depends_on_momentum"])


def test_rq2_requires_simulation_root(tmp_path):
    import pytest
    from conv_finre_plus.analysis.runner import KNOWN_RQS, AnalysisRunner
    from conv_finre_plus.common.config import AnalysisRunConfig

    assert "rq2" in KNOWN_RQS
    cfg = AnalysisRunConfig(run_name="r", output_dir=str(tmp_path), market_json_path="m",
                            trajectories_dir="t", questionnaire_path="q", rqs=["rq2"])
    with pytest.raises(ValueError, match="simulation_root"):
        AnalysisRunner(cfg).run()
