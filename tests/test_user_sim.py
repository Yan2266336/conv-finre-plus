import pytest

from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.generation.evidence import GenerationContext
from conv_finre_plus.generation.user_sim import (
    AgenticUserSimulator,
    SimulatorLeakage,
    build_simulator_prompt,
    parse_simulator_output,
)

CANDS = ["AMZN", "TSLA"]


class StubProvider:
    def __init__(self, text):
        self.text = text
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.text

    def describe(self):
        return {"name": "stub", "version": "0.1"}


def _entry(mu):
    return SnapshotEntry(mu=mu, var=1e-4, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _ctx():
    return GenerationContext(
        user_id="User_0", user_name="Yan Wang", profile={"Risk": "moderate"},
        tape_tickers=CANDS,
        snapshots_by_step={s: {"AMZN": _entry(0.01), "TSLA": _entry(0.02)}
                           for s in (1, 2, 3)},
        observed_choices={1: "AMZN", 2: "TSLA", 3: "AMZN"},
        preference=PreferenceEstimate(protocol="oracle", sign="constrained",
                                      lambda_value=0.2, gamma_value=0.1,
                                      n_evidence_steps=3),
        onboarding=[{"role": "advisor", "content": "hi"}], step_history=[],
    )


def test_prompt_never_contains_the_recorded_choice_key():
    assert "recorded_choice" not in build_simulator_prompt(_ctx(), step=3)


def test_prompt_contains_only_past_choices():
    prompt = build_simulator_prompt(_ctx(), step=3)
    tail = prompt.split("past_choices")[1]
    assert '"1"' in tail and '"2"' in tail
    assert '"3"' not in tail


def test_prompt_never_leaks_the_preference():
    prompt = build_simulator_prompt(_ctx(), step=3).lower()
    assert "lambda_value" not in prompt and "gamma_value" not in prompt


def test_parse_simulator_output_reads_json():
    out = parse_simulator_output(
        '{"choice": "TSLA", "rationale": "momentum", "confidence": 0.7}', CANDS)
    assert out == {"choice": "TSLA", "rationale": "momentum", "confidence": 0.7}


def test_parse_simulator_output_falls_back_to_ticker_extraction():
    out = parse_simulator_output("I would pick TSLA this week.", CANDS)
    assert out["choice"] == "TSLA"
    assert out["rationale"].startswith("I would pick")
    assert out["confidence"] is None


def test_parse_simulator_output_rejects_unknown_ticker():
    with pytest.raises(ValueError, match="not in the candidate set"):
        parse_simulator_output('{"choice": "NVDA", "rationale": "x"}', CANDS)


def test_parse_simulator_output_rejects_empty_text():
    with pytest.raises(ValueError, match="empty"):
        parse_simulator_output("   ", CANDS)


def test_simulate_step_marks_the_choice_as_simulated():
    provider = StubProvider('{"choice": "TSLA", "rationale": "trend"}')
    result = AgenticUserSimulator(provider, harness_name="claude_code").simulate_step(
        _ctx(), step=3)
    assert result["choice"] == "TSLA"
    assert result["choice_source"] == "simulated"
    assert result["harness"]["name"] == "stub"


def test_simulate_step_disagreeing_with_the_human_is_allowed():
    provider = StubProvider('{"choice": "TSLA", "rationale": "trend"}')
    result = AgenticUserSimulator(provider, "codex").simulate_step(_ctx(), step=3)
    assert result["choice"] != _ctx().observed_choices[3]


def test_leakage_guard_fires_if_evidence_layer_is_bypassed():
    ctx = _ctx()
    ctx.step_history = [{"note": "the user already picked AMZN at this step"}]
    with pytest.raises(SimulatorLeakage):
        build_simulator_prompt(ctx, step=3)


def test_cache_prevents_a_second_provider_call(tmp_path):
    from conv_finre_plus.common.cache import ContentCache

    provider = StubProvider('{"choice": "TSLA", "rationale": "trend"}')
    sim = AgenticUserSimulator(provider, "claude_code", cache=ContentCache(tmp_path))
    sim.simulate_step(_ctx(), step=3)
    sim.simulate_step(_ctx(), step=3)
    assert len(provider.prompts) == 1
