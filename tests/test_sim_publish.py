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


def test_refuses_a_file_containing_a_secret_value(tmp_path, monkeypatch):
    """F3: a leaked API key in a transcript blocks publishing, and the value is
    never echoed back."""
    secret = "sk-fake-0123456789abcdef"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("HF_TOKEN", "short")  # shorter than 8: not scanned
    _tree(tmp_path, text=f"env dump: OPENAI_API_KEY={secret} short")
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"User_0": {"real": "Ada Placeholder"}}))
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY") as info:
        publish_simulations(tmp_path, HubTarget(repo_id="x/y", pseudonym_map=str(mapping)),
                            dry_run=True)
    assert secret not in str(info.value) and "HF_TOKEN" not in str(info.value)


def test_upload_sends_exactly_the_checked_files(tmp_path, monkeypatch):
    """F16: upload_folder is limited to the files that passed the checks."""
    import huggingface_hub

    calls = {}

    class FakeApi:
        def __init__(self, token=None):
            calls["token"] = token

        def create_repo(self, **kw):
            calls["create_repo"] = kw

        def upload_folder(self, **kw):
            calls["upload_folder"] = kw

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr("conv_finre_plus.simulation.publish.resolve_token", lambda t: "tok")
    _tree(tmp_path)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"User_0": {"real": "Ada Placeholder"}}))
    report = publish_simulations(tmp_path, HubTarget(repo_id="x/y", pseudonym_map=str(mapping)))
    expected = sorted(str(p.relative_to(tmp_path)) for p in sim_files_to_publish(tmp_path))
    sent = calls["upload_folder"]
    assert sorted(sent["allow_patterns"]) == expected and len(expected) == 5
    assert sent["folder_path"] == str(tmp_path) and sent["repo_type"] == "dataset"
    assert "state.json" not in " ".join(sent["allow_patterns"])
    assert report.url == "https://huggingface.co/datasets/x/y"
