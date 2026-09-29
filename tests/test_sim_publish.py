import json

import pytest

from cfp_eval.hub import HubTarget
from conv_finre_plus.simulation.publish import publish_simulations, sim_files_to_publish


def _tree(root, text="picked Ticker 3"):
    ep = root / "codex" / "User_0" / "run_0"
    (ep / "transcript").mkdir(parents=True)
    (ep / "workspace").mkdir()
    (ep / "trajectory.json").write_text("{}")
    (ep / "episode_meta.json").write_text("{}")
    (ep / "env_log.jsonl").write_text("")
    (ep / "state.json").write_text("{}")
    (ep / "workspace" / "TASK.md").write_text("# task")
    (ep / "transcript" / "call_0.stdout").write_text(text)
    return ep


def test_selection(tmp_path):
    _tree(tmp_path)
    names = sorted(p.name for p in sim_files_to_publish(tmp_path))
    assert names == ["TASK.md", "call_0.stdout", "env_log.jsonl", "episode_meta.json",
                     "trajectory.json"]


def test_refuses_without_map_and_with_names(tmp_path):
    _tree(tmp_path, text="hello Ada Placeholder")
    target = HubTarget(repo_id="x/y", pseudonym_map=str(tmp_path / "missing.json"))
    with pytest.raises(RuntimeError, match="pseudonym map"):
        publish_simulations(tmp_path, target, dry_run=True)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"User_0": {"real": "Ada Placeholder"}}))
    with pytest.raises(RuntimeError, match="real participant"):
        publish_simulations(tmp_path, HubTarget(repo_id="x/y", pseudonym_map=str(mapping)),
                            dry_run=True)


def test_dry_run_ok(tmp_path):
    _tree(tmp_path)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"User_0": {"real": "Ada Placeholder"}}))
    report = publish_simulations(tmp_path, HubTarget(repo_id="x/y", pseudonym_map=str(mapping)),
                                 dry_run=True)
    assert len(report.files) == 5 and "dry run" in report.url
