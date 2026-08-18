import json
from pathlib import Path

import pytest

from conv_finre_plus.common.config import load_generation_config
from conv_finre_plus.common.schemas import Conversation
from conv_finre_plus.generation.runner import GenerationRunner, build_contexts


def _cfg(tmp_path, name="mock_multi_agent"):
    cfg = load_generation_config(f"configs/generation/{name}.yaml")
    cfg.output_dir = str(tmp_path / "out")
    cfg.cache_dir = str(tmp_path / "cache")
    return cfg


def test_contexts_are_built_for_matched_users(tmp_path):
    pairs = build_contexts(_cfg(tmp_path))
    assert len(pairs) >= 10
    case, ctx = pairs[0]
    assert ctx.user_id == case.user_id
    assert len(ctx.tape_tickers) == 10
    assert len(ctx.observed_choices) == 23


def test_end_to_end_mock_run_writes_valid_conversations(tmp_path):
    cfg = _cfg(tmp_path)
    convs = GenerationRunner(cfg).run(limit=2)

    assert len(convs) == 2
    for conv in convs:
        assert isinstance(conv, Conversation)
        assert len(conv.steps) == cfg.max_steps
        assert conv.generation.arch == "multi_agent"
        assert conv.generation.mode == "realization"
        assert len(conv.onboarding) == 4
        for step in conv.steps:
            assert step.user_turn.choice_source == "human_ground_truth"
            assert step.user_turn.choice in conv.market.candidates
            assert step.date
            assert sorted(step.advisor_panel.utility_advisor.rank) == sorted(
                conv.market.candidates)


def test_realization_choices_equal_the_human_trajectory(tmp_path):
    cfg = _cfg(tmp_path)
    case, _ = build_contexts(cfg)[0]
    conv = GenerationRunner(cfg).run(limit=1)[0]
    human = {int(s["step"]): s["asset"] for s in case.selections}
    for step in conv.steps:
        assert step.user_turn.choice == human[step.step]


def test_output_files_are_written_and_reloadable(tmp_path):
    cfg = _cfg(tmp_path)
    GenerationRunner(cfg).run(limit=1)
    root = Path(cfg.output_dir) / cfg.run_name
    manifest = json.loads((root / "run_manifest.json").read_text())
    assert manifest["run_name"] == cfg.run_name
    assert manifest["records"]
    assert manifest["tape_id"].startswith("sha256:")

    path = root / manifest["records"][0]["file"]
    Conversation.model_validate_json(path.read_text(encoding="utf-8"))


def test_cache_makes_a_second_run_cheaper(tmp_path):
    cfg = _cfg(tmp_path)
    first = GenerationRunner(cfg)
    first.run(limit=1)
    assert first.cache.stats()["misses"] > 0

    again = GenerationRunner(cfg)
    again.run(limit=1)
    assert again.cache.stats()["hits"] > 0
    assert again.cache.stats()["misses"] == 0


def test_single_agent_config_runs_and_skips_the_critic_loop(tmp_path):
    cfg = _cfg(tmp_path, "mock_single_agent")
    conv = GenerationRunner(cfg).run(limit=1)[0]
    assert conv.generation.arch == "single_agent"
    assert len(conv.steps) == cfg.max_steps
    assert all(s.critic.n_regenerations == 0 for s in conv.steps)


def test_unknown_arch_raises(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.arch = "duo_agent"
    with pytest.raises(ValueError, match="unknown arch"):
        GenerationRunner(cfg)
