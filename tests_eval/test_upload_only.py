"""Publishing results that are already on disk, without evaluating anything.

An evaluation that finished and an upload that did not is a case that has now
happened twice -- an exhausted API balance, and a publication check that was
wrong. Re-running the model to get another chance at the upload costs hours and
answers nothing.
"""
import json
import sys

import pytest


def _config(tmp_path, repo=True):
    path = tmp_path / "models.yaml"
    text = ("run_name: t\n"
            f"output_root: {tmp_path / 'out'}\n"
            "models:\n  m:\n    kind: echo\n    model: m\n")
    if repo:
        text += "hub:\n  repo_id: me/results\n  private: true\n"
    path.write_text(text, encoding="utf-8")
    return path


def _results(tmp_path):
    d = tmp_path / "out" / "cond" / "m"
    d.mkdir(parents=True)
    (d / "samples_cfp.jsonl").write_text(
        json.dumps({"doc": {"id": "User_0_step_1"}, "filtered_resps": ["{}"],
                    "json_valid": 1, "perm_valid": 1}) + "\n", encoding="utf-8")
    (d / "run_meta.json").write_text('{"model": "m"}', encoding="utf-8")


def _run(argv, monkeypatch):
    from cfp_eval import cli

    from cfp_eval.hub import UploadReport

    seen = {}

    def fake_upload(root, target, dry_run=False):
        seen["call"] = (str(root), target.repo_id, dry_run)
        return UploadReport(repo_id=target.repo_id, private=target.private)

    monkeypatch.setattr("cfp_eval.hub.upload_results", fake_upload)
    def boom(*a, **k):
        raise AssertionError("the datasets were read for an upload-only run")
    monkeypatch.setattr(cli, "find_conditions", boom)
    monkeypatch.setattr(cli, "materialize_hub_dataset", boom)

    old = sys.argv
    sys.argv = ["cli", *argv]
    try:
        cli.main()
    finally:
        sys.argv = old
    return seen


def test_upload_only_publishes_without_reading_any_dataset(tmp_path, monkeypatch):
    _results(tmp_path)
    seen = _run(["--config", str(_config(tmp_path)), "--upload-only"], monkeypatch)
    assert seen["call"][1] == "me/results"
    assert seen["call"][2] is False


def test_upload_only_honours_a_dry_run(tmp_path, monkeypatch):
    _results(tmp_path)
    seen = _run(["--config", str(_config(tmp_path)), "--upload-only",
                 "--dry-run-upload"], monkeypatch)
    assert seen["call"][2] is True


def test_upload_only_needs_no_model(tmp_path, monkeypatch):
    """There is nothing to run, so naming a model would only invite a wrong one."""
    _results(tmp_path)
    seen = _run(["--config", str(_config(tmp_path)), "--upload-only"], monkeypatch)
    assert seen["call"][1] == "me/results"


def test_output_root_follows_the_launcher_override(tmp_path, monkeypatch):
    """`run_eval.sh --output PATH` exports CFP_OUTPUT_ROOT and nothing else.

    It used to be read by nobody: the option changed no directory, and an
    upload-only run meant to publish a hand-picked subset sent the configured
    root instead -- a partial run's file among them.
    """
    other = tmp_path / "elsewhere" / "cond" / "m"
    other.mkdir(parents=True)
    (other / "samples_cfp.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("CFP_OUTPUT_ROOT", str(tmp_path / "elsewhere"))
    seen = _run(["--config", str(_config(tmp_path)), "--upload-only"], monkeypatch)
    assert seen["call"][0] == str(tmp_path / "elsewhere")


def test_upload_only_without_a_repository_says_so(tmp_path, monkeypatch):
    _results(tmp_path)
    with pytest.raises(SystemExit, match="repository"):
        _run(["--config", str(_config(tmp_path, repo=False)), "--upload-only"],
             monkeypatch)
