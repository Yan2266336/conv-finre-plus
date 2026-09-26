import pytest

from conv_finre_plus.datasets.conditions import (
    COUNTERFACTUALS,
    GEN_ARCHES,
    HISTORY_MODES,
    PREF_PROTOCOLS,
    PREF_SIGNS,
    REGIMES,
    USER_SOURCES,
    UTILITY_MODELS,
    Condition,
    baseline,
    expand,
    sweep,
)


def test_history_modes_cover_table_4():
    assert HISTORY_MODES == (
        "market_only", "onboarding_only", "recent_3", "recent_5",
        "full", "shuffled", "wrong_user", "contradictory",
    )


def test_user_sources_include_all_four_harnesses():
    assert USER_SOURCES == (
        "human", "claude_code", "codex", "openclaw", "deepseek_harness")


def test_other_dimensions():
    assert GEN_ARCHES == ("multi_agent", "single_agent")
    assert PREF_PROTOCOLS == (
        "prefix_only", "questionnaire_only", "informed_prior", "oracle")
    assert PREF_SIGNS == ("constrained", "free")
    assert UTILITY_MODELS == ("primary", "vol", "cvar_semivar", "questionnaire_ordinal")
    assert REGIMES == ("base", "bull", "bear", "sideways", "transition")
    assert COUNTERFACTUALS == (
        "none", "profile", "vol_tol_up", "vol_tol_down",
        "dd_aversion_up", "dd_aversion_down", "horizon_up", "horizon_down",
    )


def test_baseline_matches_the_spec():
    c = baseline()
    assert c.history == "full"
    assert c.user_source == "human"
    assert c.gen_arch == "multi_agent"
    assert c.pref_protocol == "informed_prior"
    assert c.sign == "free"
    assert c.utility_model == "primary"
    assert c.regime == "base"
    assert c.counterfactual == "none"
    assert c.seed == 0


def test_baseline_accepts_overrides():
    assert baseline(history="shuffled", seed=7).history == "shuffled"
    assert baseline(seed=7).seed == 7


def test_invalid_dimension_value_is_rejected():
    with pytest.raises(ValueError):
        Condition(history="time_travel")


def test_slug_is_stable_and_filename_safe():
    slug = baseline().slug()
    assert slug == (
        "hist-full__src-human__arch-multi_agent__pref-informed_prior"
        "__sign-free__util-primary__regime-base__cf-none"
    )
    assert baseline().slug() == baseline().slug()
    assert "/" not in slug and " " not in slug


def test_slug_distinguishes_conditions():
    assert baseline().slug() != baseline(history="shuffled").slug()


def test_sweep_varies_one_dimension_only():
    conditions = sweep("history")
    assert len(conditions) == len(HISTORY_MODES)
    assert [c.history for c in conditions] == list(HISTORY_MODES)
    assert {c.user_source for c in conditions} == {"human"}


def test_sweep_accepts_an_explicit_value_subset():
    assert [c.history for c in sweep("history", ["full", "shuffled"])] == [
        "full", "shuffled"]


def test_sweep_accepts_a_custom_base():
    conditions = sweep("sign", base=baseline(history="recent_3"))
    assert {c.history for c in conditions} == {"recent_3"}
    assert [c.sign for c in conditions] == list(PREF_SIGNS)


def test_sweep_rejects_an_unknown_dimension():
    with pytest.raises(ValueError, match="unknown dimension"):
        sweep("weather")


def test_sweep_rejects_an_unknown_value():
    with pytest.raises(ValueError, match="not a valid history"):
        sweep("history", ["sideways_glance"])


def test_expand_deduplicates():
    specs = [{"sweep": "history", "values": ["full"]}, {"baseline": {}}]
    assert len(expand(specs)) == 1


def test_expand_handles_mixed_specs():
    specs = [
        {"sweep": "history"},
        {"sweep": "sign"},
        {"baseline": {"user_source": "claude_code"}},
    ]
    conditions = expand(specs)
    assert len(conditions) == len(HISTORY_MODES) + 1 + 1
    assert any(c.user_source == "claude_code" for c in conditions)


def test_expand_refuses_an_explosive_config():
    with pytest.raises(ValueError, match="max_conditions"):
        expand([{"sweep": "history"}, {"sweep": "user_source"}], max_conditions=3)


def test_expand_rejects_a_malformed_spec():
    with pytest.raises(ValueError, match="needs 'sweep' or 'baseline'"):
        expand([{"nonsense": 1}])


def test_the_primary_condition_is_the_first_declared_baseline():
    from conv_finre_plus.datasets.conditions import primary_condition

    specs = [
        {"baseline": {"gen_arch": "single_agent"}},
        {"sweep": "history", "base": {"gen_arch": "single_agent"}},
    ]
    assert primary_condition(specs).gen_arch == "single_agent"
    assert primary_condition(specs).history == "full"


def test_a_sweep_only_config_has_no_primary_condition():
    from conv_finre_plus.datasets.conditions import primary_condition

    assert primary_condition([{"sweep": "history", "base": {}}]) is None
