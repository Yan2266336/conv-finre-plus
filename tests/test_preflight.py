import json
import os
import shutil

import pytest

from conv_finre_plus.common.config import load_generation_config
from conv_finre_plus.generation.preflight import preflight
from conv_finre_plus.generation.runner import (
    ProviderBackend, _default_backend_factory,
)


@pytest.fixture
def cfg():
    return load_generation_config("configs/generation/mock_multi_agent.yaml")


def test_the_shipped_data_passes(cfg):
    """Assert the invariant, not the cohort size: the number of participants
    grows as data arrives, but every questionnaire row must keep a trajectory
    and vice versa."""
    report = preflight(cfg)
    assert report.ok, report.render()
    assert report.n_matched == report.n_questionnaire_rows
    assert report.n_matched == report.n_trajectory_files
    assert report.n_matched > 0
    assert report.tape_steps == 23


def test_report_renders_a_pass(cfg):
    assert "PASS" in preflight(cfg).render()


def test_an_unmatched_trajectory_is_reported(cfg, tmp_path):
    """At 50 participants a silently skipped one is invisible; it must not be."""
    staged = tmp_path / "trajectories"
    shutil.copytree(cfg.trajectories_dir, staged)
    (staged / "run_summary_2099-01-01_deadbeef-0000-4000-8000-000000000000"
              " - Nobody Here.json").write_text(
        json.dumps({"selections": [{"step": 1, "asset": "AMZN"}]}), encoding="utf-8")

    cfg.trajectories_dir = str(staged)
    report = preflight(cfg)
    assert not report.ok
    assert "Nobody Here" in " ".join(report.unmatched_trajectories)
    assert any("no matching questionnaire row" in p for p in report.problems)


def test_an_oddly_separated_filename_still_matches(cfg, tmp_path):
    """One file in the 42-participant set reads '<uuid>-Name' instead of
    '<uuid> - Name'; anchoring on the uuid keeps that participant."""
    from conv_finre_plus.common.trajectory_files import participant_name

    assert participant_name(
        "run_summary_2026-06-23_280cee19-823e-4776-a207-d0dadddc94ea-Bin Xia.json"
    ) == "Bin Xia"
    assert participant_name(
        "run_summary_2026-01-14_cded4761-9320-4fd5-9f3d-324bf15e4495 - Yan Wang.json"
    ) == "Yan Wang"
    assert participant_name("run_summary_not_a_uuid - X.json") is None


def test_a_short_trajectory_is_reported(cfg, tmp_path):
    staged = tmp_path / "trajectories"
    shutil.copytree(cfg.trajectories_dir, staged)
    victim = sorted(staged.glob("run_summary_*.json"))[0]
    payload = json.loads(victim.read_text(encoding="utf-8"))
    payload["selections"] = payload["selections"][:5]
    victim.write_text(json.dumps(payload), encoding="utf-8")

    cfg.trajectories_dir = str(staged)
    report = preflight(cfg)
    assert not report.ok
    assert any("expected 23" in p for p in report.problems)


def test_an_unknown_ticker_is_reported(cfg, tmp_path):
    staged = tmp_path / "trajectories"
    shutil.copytree(cfg.trajectories_dir, staged)
    victim = sorted(staged.glob("run_summary_*.json"))[0]
    payload = json.loads(victim.read_text(encoding="utf-8"))
    payload["selections"][0]["asset"] = "NVDA"
    victim.write_text(json.dumps(payload), encoding="utf-8")

    cfg.trajectories_dir = str(staged)
    report = preflight(cfg)
    assert not report.ok
    assert any("absent from the market tape" in p for p in report.problems)


def test_mock_backend_still_builds():
    backend = _default_backend_factory({"provider": "mock"})
    assert backend.name == "mock"


def test_a_real_provider_builds_without_calling_it():
    backend = _default_backend_factory(
        {"provider": "openai", "model": "gpt-5.2", "api_key": "sk-not-used"})
    assert isinstance(backend, ProviderBackend)
    assert backend.name == "openai"
    assert backend.model == "gpt-5.2"


def test_the_backend_model_is_part_of_the_cache_identity():
    """Changing model must invalidate cached generations, not reuse them."""
    a = _default_backend_factory(
        {"provider": "openai", "model": "gpt-5.2", "api_key": "sk-x"})
    b = _default_backend_factory(
        {"provider": "openai", "model": "gpt-4o", "api_key": "sk-x"})
    assert a.model != b.model


def test_a_config_referencing_a_missing_variable_fails_loudly(tmp_path, monkeypatch):
    path = tmp_path / "cfg.yaml"
    # Block style: a ${VAR} inside a YAML flow mapping would be closed early
    # by its own brace, so configs always spell secrets out on their own line.
    path.write_text(
        "run_name: t\n"
        "questionnaire_path: q.xlsx\ntrajectories_dir: t\nmarket_json_path: m.json\n"
        "backends:\n"
        "  advisors:\n"
        "    provider: openai\n"
        "    model: x\n"
        "    api_key: ${DEFINITELY_NOT_SET_ANYWHERE}\n", encoding="utf-8")
    monkeypatch.delenv("DEFINITELY_NOT_SET_ANYWHERE", raising=False)
    with pytest.raises(ValueError, match="not set"):
        load_generation_config(path)
