"""Publishing the evaluation sets to the Hub.

A condition file's name is all eight of its axes, which is unreadable as a
config name. A config is named by what makes it different instead.
"""
import json

import pytest

from conv_finre_plus.datasets.conditions import baseline
from conv_finre_plus.datasets.publish import (
    check_conversations, config_name, plan_publication, readme_for,
)


def test_the_baseline_is_named_after_its_history():
    base = baseline().as_dict()
    assert config_name(base, base) == "hist-full"


def test_a_one_axis_sweep_is_named_after_that_axis():
    base = baseline().as_dict()
    assert config_name(baseline(history="wrong_user").as_dict(), base) == \
        "hist-wrong_user"
    assert config_name(baseline(pref_protocol="oracle").as_dict(), base) == \
        "pref-oracle"
    assert config_name(baseline(utility_model="vol").as_dict(), base) == "util-vol"
    assert config_name(baseline(sign="constrained").as_dict(), base) == \
        "sign-constrained"


def test_several_differences_are_all_named():
    base = baseline().as_dict()
    other = baseline(history="shuffled", sign="constrained").as_dict()
    assert config_name(other, base) == "hist-shuffled__sign-constrained"


def test_without_a_baseline_a_config_is_named_by_its_history():
    """history_ablation only sweeps; nothing in it is the centre."""
    assert config_name(baseline(history="recent_3").as_dict(), None) == \
        "hist-recent_3"


def _dataset(tmp_path, conditions):
    root = tmp_path / "ds"
    root.mkdir()
    entries = []
    for cond in conditions:
        name = f"{cond.slug()}.jsonl"
        (root / name).write_text(json.dumps({
            "id": "User_0_step_1", "user_id": "User_0", "step": 1, "date": "",
            "messages": [{"role": "user", "content": "hello"}],
            "prompt": "[USER]\nhello", "labels": {}, "meta": {},
        }) + "\n", encoding="utf-8")
        entries.append({"condition": cond.as_dict(), "file": name,
                        "n_records": 1, "valid": True})
    (root / "dataset_manifest.json").write_text(json.dumps({
        "run_name": "ds", "n_users": 1, "main_file": f"{conditions[0].slug()}.jsonl",
        "conditions": entries}), encoding="utf-8")
    return root


def test_a_plan_names_every_config_uniquely(tmp_path):
    conditions = [baseline(), baseline(history="wrong_user"),
                  baseline(pref_protocol="oracle")]
    root = _dataset(tmp_path, conditions)
    plan = plan_publication(root, repo_id="me/ds", baseline=baseline().as_dict())
    assert sorted(plan.configs) == ["hist-full", "hist-wrong_user", "pref-oracle"]
    assert plan.default_config == "hist-full"
    assert len(set(plan.configs)) == len(plan.configs)


def test_the_readme_declares_every_config_and_the_default(tmp_path):
    conditions = [baseline(), baseline(history="wrong_user")]
    plan = plan_publication(_dataset(tmp_path, conditions), repo_id="me/ds",
                            baseline=baseline().as_dict())
    text = readme_for(plan)
    assert "config_name: hist-full" in text
    assert "config_name: hist-wrong_user" in text
    assert "path: hist-wrong_user/test-*.parquet" in text
    assert "default: true" in text


def test_a_real_name_in_a_conversation_stops_the_upload(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(json.dumps({
        "id": "x", "messages": [{"role": "user", "content": "I am Ada Placeholder"}],
        "prompt": "[USER]\nI am Ada Placeholder", "labels": {}, "meta": {},
    }) + "\n", encoding="utf-8")
    problems = check_conversations([path], ["Ada Placeholder"])
    assert problems and "Ada" in problems[0]


def test_no_pseudonym_map_stops_the_upload(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"id": "x", "messages": [], "prompt": ""}\n', encoding="utf-8")
    problems = check_conversations([path], [])
    assert problems and "pseudonym" in problems[0].lower()


def test_without_a_baseline_the_default_config_is_the_full_history(tmp_path):
    """Alphabetical order would make `hist-contradictory` the default, which is
    the last thing anyone loading the dataset unqualified wants."""
    conditions = [baseline(history=h) for h in
                  ("contradictory", "full", "market_only", "shuffled")]
    root = _dataset(tmp_path, conditions)
    (root / "dataset_manifest.json").write_text(json.dumps({
        **json.loads((root / "dataset_manifest.json").read_text()),
        "main_file": None}), encoding="utf-8")
    plan = plan_publication(root, repo_id="me/ds", baseline=None)
    assert plan.default_config == "hist-full"


def test_the_first_config_is_the_default_when_there_is_no_full_history(tmp_path):
    conditions = [baseline(history="shuffled"), baseline(history="recent_3")]
    root = _dataset(tmp_path, conditions)
    (root / "dataset_manifest.json").write_text(json.dumps({
        **json.loads((root / "dataset_manifest.json").read_text()),
        "main_file": None}), encoding="utf-8")
    plan = plan_publication(root, repo_id="me/ds", baseline=None)
    assert plan.default_config == "hist-recent_3"


def test_a_counterfactual_baseline_is_not_named_like_the_plain_one():
    """In the intervention repository the control carries a profile block;
    calling it `hist-full` would make it indistinguishable, by name, from the
    main repository's `hist-full`, which has none."""
    base = baseline(counterfactual="profile").as_dict()
    assert config_name(base, base) == "cf-profile"
    assert config_name(baseline(counterfactual="vol_tol_up").as_dict(), base) == "cf-vol_tol_up"
    plain = baseline().as_dict()
    assert config_name(plain, plain) == "hist-full"
