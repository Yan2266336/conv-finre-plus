import json
import os

import pytest

from conv_finre_plus.common.config import load_dataset_config
from conv_finre_plus.datasets.runner import DatasetRunner

PUBLISHED = "../evaluation/conv_finre_eval_10users.jsonl"
CONFIG = "configs/datasets/legacy_parity.yaml"

pytestmark = pytest.mark.skipif(
    not os.path.exists(PUBLISHED), reason="published eval jsonl not available"
)


@pytest.fixture(scope="module")
def published():
    with open(PUBLISHED, encoding="utf-8") as f:
        return {json.loads(line)["id"]: json.loads(line) for line in f}


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    cfg = load_dataset_config(CONFIG)
    cfg.output_dir = str(tmp_path_factory.mktemp("parity"))
    manifest = DatasetRunner(cfg).run()
    path = os.path.join(cfg.output_dir, cfg.run_name,
                        manifest["conditions"][0]["file"])
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["id"]: json.loads(line) for line in f}


def test_same_record_ids(published, rebuilt):
    assert set(rebuilt) == set(published)
    assert len(rebuilt) == 230


def test_labels_match_exactly(published, rebuilt):
    mismatches = []
    for rid, want in published.items():
        got = rebuilt[rid]["labels"]
        for key in ("utility_rank", "momentum_rank", "safety_rank", "user_choice"):
            if got[key] != want["labels"][key]:
                mismatches.append((rid, key, want["labels"][key], got[key]))
    assert mismatches == [], mismatches[:5]


def test_messages_match_exactly(published, rebuilt):
    mismatches = []
    for rid, want in published.items():
        got = rebuilt[rid]["messages"]
        if len(got) != len(want["messages"]):
            mismatches.append((rid, "length", len(want["messages"]), len(got)))
            continue
        for i, (a, b) in enumerate(zip(want["messages"], got)):
            if a["role"] != b["role"] or a["content"].strip() != b["content"].strip():
                mismatches.append((rid, i, a["content"][:80], b["content"][:80]))
                break
    assert mismatches == [], mismatches[:3]


def test_step_and_date_match(published, rebuilt):
    for rid, want in published.items():
        assert rebuilt[rid]["step"] == want["step"]
        assert rebuilt[rid]["date"] == want["date"]


def test_candidate_tickers_match(published, rebuilt):
    for rid, want in published.items():
        assert sorted(rebuilt[rid]["meta"]["candidate_tickers"]) == sorted(
            want["meta"]["candidate_tickers"])
