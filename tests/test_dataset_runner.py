import json
import os

import pytest

from conv_finre_plus.common.config import load_dataset_config
from conv_finre_plus.datasets.runner import DatasetRunner, load_inputs

CONFIG = "configs/datasets/history_ablation.yaml"

pytestmark = pytest.mark.skipif(
    not os.path.isdir("../user_conversation"),
    reason="legacy user_conversation/ not available",
)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    cfg = load_dataset_config(CONFIG)
    cfg.output_dir = str(tmp_path_factory.mktemp("ds"))
    return cfg


@pytest.fixture(scope="module")
def manifest(cfg):
    return DatasetRunner(cfg).run()


def test_inputs_load_all_users(cfg):
    inputs = load_inputs(cfg)
    assert len(inputs.conversations) == 10
    assert len(inputs.trajectories) == 10
    assert len(inputs.tape.tickers) == 10


def test_priors_are_leave_one_out(cfg):
    inputs = load_inputs(cfg)
    assert len(inputs.priors) == 10
    assert len(set(inputs.priors.values())) > 1     # not a single shared value


def test_users_align_to_questionnaire_rows_by_numeric_suffix():
    """String-sorting ids puts User_10 before User_2 -- wrong at 50 users."""
    ids = [f"User_{i}" for i in range(12)]
    assert sorted(ids) != sorted(ids, key=lambda u: int(u.rsplit("_", 1)[-1]))
    assert sorted(ids, key=lambda u: int(u.rsplit("_", 1)[-1]))[10] == "User_10"


def test_risk_scores_follow_the_questionnaire_row_not_the_sort_order(cfg):
    from conv_finre_plus.common.questionnaire import (
        encode_risk_features, load_questionnaire,
    )

    inputs = load_inputs(cfg)
    encoded = encode_risk_features(load_questionnaire(cfg.questionnaire_path))
    for user_id, scores in inputs.risk_scores.items():
        row = encoded.iloc[int(user_id.rsplit("_", 1)[-1])]
        for item, value in scores.items():
            assert value == pytest.approx(float(row[item]))


def test_run_writes_one_file_per_condition(cfg, manifest):
    assert len(manifest["conditions"]) == 8
    root = os.path.join(cfg.output_dir, cfg.run_name)
    for entry in manifest["conditions"]:
        assert entry["valid"], entry
        assert os.path.exists(os.path.join(root, entry["file"]))
        assert entry["n_records"] == 230
        assert entry["leakage_violations"] == 0


def test_manifest_records_the_condition(manifest):
    histories = {e["condition"]["history"] for e in manifest["conditions"]}
    assert histories == {
        "market_only", "onboarding_only", "recent_3", "recent_5",
        "full", "shuffled", "wrong_user", "contradictory",
    }


def test_every_written_record_is_valid_json(cfg, manifest):
    root = os.path.join(cfg.output_dir, cfg.run_name)
    path = os.path.join(root, manifest["conditions"][0]["file"])
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 230
    assert all("final_rank" in r["messages"][-1]["content"] for r in rows)


def test_market_only_has_the_shortest_prompts(cfg, manifest):
    root = os.path.join(cfg.output_dir, cfg.run_name)
    lengths = {}
    for entry in manifest["conditions"]:
        with open(os.path.join(root, entry["file"]), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        lengths[entry["condition"]["history"]] = sum(
            len(r["prompt"]) for r in rows) / len(rows)
    assert lengths["market_only"] < lengths["onboarding_only"] < lengths["full"]


def test_wrong_user_donor_is_never_the_target(cfg, manifest):
    root = os.path.join(cfg.output_dir, cfg.run_name)
    entry = next(e for e in manifest["conditions"]
                 if e["condition"]["history"] == "wrong_user")
    with open(os.path.join(root, entry["file"]), encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert row["meta"]["donor_user_id"] != row["user_id"]


def test_priors_come_from_behaviour_not_the_questionnaire(cfg):
    """Default prior_source is population_loo: the questionnaire never reaches
    the labels."""
    from conv_finre_plus.common.preference import fit_loo_population_priors, fit_map

    assert cfg.prior_source == "population_loo"
    inputs = load_inputs(cfg)
    oracle = {u: fit_map(t, sign="constrained")
              for u, t in inputs.trajectories.items()}
    expected = fit_loo_population_priors(oracle)
    for user, prior in expected.items():
        assert inputs.priors[user] == pytest.approx(prior)


def test_questionnaire_prior_source_is_still_available(cfg):
    """Kept for the §5.5 validity comparison, just not as the default."""
    import copy

    variant = copy.deepcopy(cfg)
    variant.prior_source = "questionnaire_loo"
    behavioural = load_inputs(cfg).priors
    survey = load_inputs(variant).priors
    assert set(behavioural) == set(survey)
    assert behavioural != survey


def test_unknown_prior_source_is_rejected(cfg):
    import copy

    variant = copy.deepcopy(cfg)
    variant.prior_source = "astrology"
    with pytest.raises(ValueError, match="unknown prior_source"):
        load_inputs(variant)


def test_no_main_link_without_a_declared_baseline(manifest, cfg):
    """history_ablation sweeps history and declares no baseline, so nothing
    in it can honestly be called the main file."""
    from pathlib import Path

    root = Path(cfg.output_dir) / cfg.run_name
    assert not (root / "main.jsonl").exists()
    assert manifest.get("main_file") is None


def test_the_baseline_condition_gets_a_short_name(tmp_path):
    """Fifteen file names differing in one field each is not something to read
    by eye, so the one everything is compared against is also `main.jsonl`."""
    from pathlib import Path

    from conv_finre_plus.common.config import load_dataset_config

    cfg = load_dataset_config("configs/datasets/legacy_parity.yaml")
    cfg.output_dir = str(tmp_path)
    result = DatasetRunner(cfg).run()

    root = Path(cfg.output_dir) / cfg.run_name
    link = root / "main.jsonl"
    assert link.is_symlink(), "main.jsonl should be a link, not a second copy"
    assert link.resolve() == (root / result["main_file"]).resolve()
    assert result["main_file"].startswith("hist-full__")
    assert link.read_text(encoding="utf-8") == (
        root / result["main_file"]).read_text(encoding="utf-8")


def test_rebuilding_repoints_a_stale_short_name(tmp_path):
    from pathlib import Path

    from conv_finre_plus.common.config import load_dataset_config

    cfg = load_dataset_config("configs/datasets/legacy_parity.yaml")
    cfg.output_dir = str(tmp_path)
    DatasetRunner(cfg).run()
    root = Path(cfg.output_dir) / cfg.run_name
    (root / "main.jsonl").unlink()
    (root / "main.jsonl").symlink_to("gone.jsonl")

    result = DatasetRunner(cfg).run()
    assert (root / "main.jsonl").resolve() == (root / result["main_file"]).resolve()
