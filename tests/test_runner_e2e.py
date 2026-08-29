import os
import json
import json
from pathlib import Path

import pytest

from conv_finre_plus.common.config import load_generation_config
from conv_finre_plus.common.schemas import Conversation
from conv_finre_plus.generation.runner import (
    GenerationRunner, ProviderBackend, build_contexts,
)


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
    root = Path(cfg.output_dir) / cfg.arch / cfg.run_name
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
    """No critic and no coordinator -- but the code guards still apply.

    Regenerations are not evidence of a critic here: both arms enforce company
    names and each advisor's own ranking head in code, and a guard that ran in
    only one arm would show up in the paired comparison as an effect of the
    architecture.
    """
    cfg = _cfg(tmp_path, "mock_single_agent")
    conv = GenerationRunner(cfg).run(limit=1)[0]
    assert conv.generation.arch == "single_agent"
    assert len(conv.steps) == cfg.max_steps
    roles_called = {call.role for step in conv.steps for call in step.provenance}
    assert roles_called == {"single_agent"}
    assert not any("consistency_critic" in r or "coordinator" in r
                   for r in roles_called)


def test_unknown_arch_raises(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.arch = "duo_agent"
    with pytest.raises(ValueError, match="unknown arch"):
        GenerationRunner(cfg)


def test_the_architecture_is_a_directory_level(tmp_path):
    """The two arms are a paired experiment; their outputs must not be
    mistaken for one another when someone opens the folder later."""
    multi = _cfg(tmp_path, "mock_multi_agent")
    single = _cfg(tmp_path, "mock_single_agent")
    single.output_dir = multi.output_dir

    GenerationRunner(multi).run(limit=1)
    GenerationRunner(single).run(limit=1)

    assert (Path(multi.output_dir) / "multi_agent" / multi.run_name).is_dir()
    assert (Path(single.output_dir) / "single_agent" / single.run_name).is_dir()


def test_run_config_txt_records_the_models_used(tmp_path):
    cfg = _cfg(tmp_path)
    GenerationRunner(cfg).run(limit=1)

    text = (Path(cfg.output_dir) / cfg.arch / cfg.run_name
            / "RUN_CONFIG.txt").read_text(encoding="utf-8")
    assert cfg.run_name in text
    assert cfg.arch in text and cfg.mode in text
    for role in cfg.backends:
        assert role in text
    assert "preference protocol" in text
    assert "market tape" in text
    assert "llm calls" in text


def test_run_config_txt_does_not_leak_secrets(tmp_path):
    """It is a record of how the batch was made, not of how to authenticate."""
    cfg = _cfg(tmp_path)
    cfg.backends["advisors"] = {"provider": "mock", "model": "mock",
                                "api_key": "sk-super-secret-value"}
    GenerationRunner(cfg).run(limit=1)

    text = (Path(cfg.output_dir) / cfg.arch / cfg.run_name
            / "RUN_CONFIG.txt").read_text(encoding="utf-8")
    assert "sk-super-secret-value" not in text
    assert "api_key" not in text


class _Flaky:
    """Fails with a transient error a fixed number of times, then succeeds."""

    def __init__(self, failures, error=None):
        self.failures = failures
        self.calls = 0
        self.error = error or RuntimeError("503 UNAVAILABLE. high demand")

    def generate(self, system_prompt, user_prompt):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return "ok"


def test_a_transient_error_is_retried_rather_than_losing_the_run():
    flaky = _Flaky(failures=2)
    backend = ProviderBackend(flaky, name="google_genai", model="gemini-3.5-flash",
                              base_delay=0.0)
    assert backend.generate("s", "u") == "ok"
    assert flaky.calls == 3


def test_a_permanent_error_is_raised_immediately():
    flaky = _Flaky(failures=99, error=ValueError("invalid api key"))
    backend = ProviderBackend(flaky, name="openai", model="gpt-4o", base_delay=0.0)
    with pytest.raises(ValueError, match="invalid api key"):
        backend.generate("s", "u")
    assert flaky.calls == 1, "an auth failure must not be retried five times"


def test_retries_are_capped():
    flaky = _Flaky(failures=99)
    backend = ProviderBackend(flaky, name="google_genai", model="gemini-3.5-flash",
                              max_attempts=3, base_delay=0.0)
    with pytest.raises(RuntimeError):
        backend.generate("s", "u")
    assert flaky.calls == 3


def test_running_out_of_credits_is_not_retried():
    # A 429 usually means "slow down", but this one will not clear by waiting.
    error = RuntimeError(
        "Error code: 429 - {'error': {'message': 'You have no credits "
        "remaining.', 'type': 'insufficient_quota', "
        "'code': 'credit_balance_exhausted'}}")
    flaky = _Flaky(failures=99, error=error)
    backend = ProviderBackend(flaky, name="openai", model="gpt-4o", base_delay=0.0)
    with pytest.raises(RuntimeError):
        backend.generate("s", "u")
    assert flaky.calls == 1, "backing off cannot conjure credits"


def test_an_ordinary_rate_limit_is_still_retried():
    error = RuntimeError("Error code: 429 - rate limit exceeded, please slow down")
    flaky = _Flaky(failures=1, error=error)
    backend = ProviderBackend(flaky, name="openai", model="gpt-4o", base_delay=0.0)
    assert backend.generate("s", "u") == "ok"
    assert flaky.calls == 2


def test_verification_does_not_follow_generation_to_a_cheaper_model():
    """The arms differ in model, so the check must not.

    Reading past a concession -- "Amazon is the safest option. However, Merck
    ... is the fitting choice" -- is exactly what a weaker reader misses, and
    it is the failure the guard exists to catch.
    """
    single = load_generation_config("configs/generation/real_single_agent.yaml")
    multi = load_generation_config("configs/generation/real_multi_agent.yaml")

    # Whichever model each arm generates with, both read advice with the same
    # one: a check that varies between the arms becomes a difference the
    # paired comparison cannot separate from the architecture.
    assert (single.backends["advice_verifier"]["model"]
            == multi.backends["advice_verifier"]["model"])
    assert (single.backends["advice_verifier"]["model"]
            != single.backends["single_agent"]["model"]), \
        "reading past a concession is what a weaker reader misses"


def test_every_conversation_names_the_run_that_made_it(tmp_path):
    from conv_finre_plus.common.provenance import conversations_share_one_run, run_ids

    cfg = _cfg(tmp_path)
    runner = GenerationRunner(cfg)
    runner.run(limit=2)
    root = os.path.join(cfg.output_dir, cfg.arch, cfg.run_name)

    assert len(run_ids(root)) == 1
    assert conversations_share_one_run(root) == []


def test_a_directory_holding_two_runs_is_reported(tmp_path):
    """A stopped re-run overwrites part of what was there and says nothing.

    Every quality check passed on a directory where seven participants came
    from a different version of the guards than the other thirty-five.
    """
    from conv_finre_plus.common.provenance import conversations_share_one_run

    cfg = _cfg(tmp_path)
    GenerationRunner(cfg).run(limit=2)
    root = os.path.join(cfg.output_dir, cfg.arch, cfg.run_name)

    stale = json.loads(open(os.path.join(root, "User_0.json")).read())
    stale["generation"]["run_id"] = "an-earlier-run"
    with open(os.path.join(root, "User_0.json"), "w") as handle:
        json.dump(stale, handle)

    problems = conversations_share_one_run(root)
    assert problems and "mixes 2 runs" in problems[0]


def test_unstamped_conversations_are_not_treated_as_one_run():
    """An empty run id is the absence of an answer, not a shared answer.

    Counting it as an id passes a directory on exactly the property that
    cannot be checked there.
    """
    from conv_finre_plus.common.provenance import conversations_share_one_run
    import tempfile

    root = tempfile.mkdtemp()
    for i in range(2):
        with open(os.path.join(root, f"User_{i}.json"), "w") as handle:
            json.dump({"generation": {"run_id": ""}}, handle)
    problems = conversations_share_one_run(root)
    assert problems and "no run id" in problems[0]
