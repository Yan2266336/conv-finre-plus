import pytest
from pydantic import ValidationError

from conv_finre_plus.common.schemas import (
    SCHEMA_VERSION,
    AdvisorPanel,
    AdvisorTurn,
    Conversation,
    GenerationInfo,
    MarketInfo,
    PreferenceEstimate,
    SnapshotEntry,
    SourceInfo,
    StepRecord,
    UserTurn,
)


def _snapshot():
    return {
        "AMZN": SnapshotEntry(mu=0.006, var=1.4e-4, mdd=0.008, ret_7d=0.039,
                              vol=0.0117, current_price=230.98,
                              price_trend=[222.31, 223.13, 222.69, 221.30,
                                           221.47, 224.56, 230.98]),
        "TSLA": SnapshotEntry(mu=0.008, var=1.9e-4, mdd=0.015, ret_7d=0.049,
                              vol=0.0139, current_price=335.58,
                              price_trend=[319.91, 322.27, 329.65, 339.03,
                                           340.84, 339.38, 335.58]),
    }


def _step(choice_source="human_ground_truth"):
    return StepRecord(
        step=1,
        date="2025-08-15",
        market_snapshot=_snapshot(),
        preference_used_in_generation=PreferenceEstimate(
            protocol="oracle", sign="constrained",
            lambda_value=0.23, gamma_value=0.13, n_evidence_steps=23),
        advisor_panel=AdvisorPanel(
            utility_advisor=AdvisorTurn(msg="u", rank=["AMZN", "TSLA"]),
            momentum_advisor=AdvisorTurn(msg="m", rank=["TSLA", "AMZN"]),
            safety_advisor=AdvisorTurn(msg="s", rank=["AMZN", "TSLA"]),
        ),
        user_turn=UserTurn(msg="I pick AMZN", choice="AMZN",
                           choice_source=choice_source),
    )


def test_schema_version_is_cfp1():
    assert SCHEMA_VERSION == "cfp-1"


def test_conversation_roundtrips_through_json():
    conv = Conversation(
        user_id="User_0", user_name="User_0",
        source=SourceInfo(kind="human", run_idx=0),
        generation=GenerationInfo(arch="multi_agent", mode="realization",
                                  config_fingerprint="sha256:abc"),
        market=MarketInfo(tape_id="tape-1", regime="base",
                          candidates=["AMZN", "TSLA"]),
        onboarding=[{"role": "advisor", "content": "hi"},
                    {"role": "user", "content": "hello"}],
        steps=[_step()],
    )
    restored = Conversation.model_validate_json(conv.model_dump_json())
    assert restored.schema_version == "cfp-1"
    assert restored.steps[0].user_turn.choice == "AMZN"
    assert restored.steps[0].market_snapshot["TSLA"].mu == pytest.approx(0.008)


def test_choice_source_must_be_a_known_value():
    with pytest.raises(ValidationError):
        _step(choice_source="guessed")


def test_advisor_rank_must_not_contain_duplicates():
    with pytest.raises(ValidationError):
        AdvisorTurn(msg="x", rank=["AMZN", "AMZN"])


def test_price_trend_must_be_non_empty():
    with pytest.raises(ValidationError):
        SnapshotEntry(mu=0.0, var=0.0, mdd=0.0, ret_7d=0.0, vol=0.0,
                      current_price=1.0, price_trend=[])


def test_a_config_path_may_embed_an_environment_variable(tmp_path, monkeypatch):
    """A machine-specific root has to come from the environment, and a path is
    a prefix plus a fixed tail -- so whole-value substitution is not enough."""
    from conv_finre_plus.common.config import load_analysis_config

    monkeypatch.setenv("CFP_HARNESS_ROOT", "/somewhere/results")
    path = tmp_path / "a.yaml"
    path.write_text(
        "run_name: t\noutput_dir: results\n"
        "market_json_path: data/m.json\ntrajectories_dir: data/t\n"
        "questionnaire_path: data/q.xlsx\n"
        "harness_roots:\n  full: ${CFP_HARNESS_ROOT}/conv_finre\n",
        encoding="utf-8")
    cfg = load_analysis_config(path)
    assert cfg.harness_roots["full"] == "/somewhere/results/conv_finre"


def test_an_unset_variable_in_a_path_is_named_in_the_error(tmp_path, monkeypatch):
    from conv_finre_plus.common.config import load_analysis_config

    monkeypatch.delenv("CFP_HARNESS_ROOT", raising=False)
    path = tmp_path / "a.yaml"
    path.write_text(
        "run_name: t\noutput_dir: results\n"
        "market_json_path: data/m.json\ntrajectories_dir: data/t\n"
        "questionnaire_path: data/q.xlsx\n"
        "harness_roots:\n  full: ${CFP_HARNESS_ROOT}/conv_finre\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="CFP_HARNESS_ROOT"):
        load_analysis_config(path)
