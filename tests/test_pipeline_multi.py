import json
import pytest

from conv_finre_plus.common.references import build_reference_views
from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.common.tickers import company_name, spoken_symbols
from conv_finre_plus.generation.evidence import GenerationContext
from conv_finre_plus.generation.pipeline_multi import MultiAgentPipeline, ScriptedBackend
from conv_finre_plus.generation.verify import AdviceVerifier

CANDS = ["AMZN", "TSLA"]

ADVISORS_OK = (
    "utility: A steady pick for you (Tesla).\n"
    "momentum: Strongest recent run (Tesla).\n"
    "risk: Calmest name here (Amazon).\n"
)

# The same panel spoken in ticker symbols, which the pipeline must not emit.
ADVISORS_SYMBOLS = (
    "utility: A steady pick for you (TSLA).\n"
    "momentum: Strongest recent run (TSLA).\n"
    "risk: Calmest name here (AMZN).\n"
)
OK_CRITIQUE = '{"ok": true, "violations": []}'
OK_COORD = '{"accept": true, "reason": "ok"}'


def _entry(mu, var):
    return SnapshotEntry(mu=mu, var=var, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _ctx():
    return GenerationContext(
        user_id="User_0", user_name="Yan Wang", profile={"Risk": "moderate"},
        tape_tickers=CANDS,
        snapshots_by_step={1: {"AMZN": _entry(0.01, 1e-4),
                               "TSLA": _entry(0.02, 4e-4)}},
        observed_choices={1: "AMZN"},
        preference=PreferenceEstimate(protocol="oracle", sign="constrained",
                                      lambda_value=0.2, gamma_value=0.1,
                                      n_evidence_steps=23),
        onboarding=[], step_history=[],
    )


def _views(ctx):
    return build_reference_views(ctx.snapshots_by_step[1], CANDS,
                                 lam_c=0.2, gam_c=0.1, lam_f=0.2, gam_f=0.1)


def _pipeline(user_msgs, critiques, coords=None, max_regenerations=2,
              advisors=None):
    return MultiAgentPipeline(
        backends={
            "profile_interpreter": ScriptedBackend({"profile_interpreter": ["cues"]}),
            "market_narrator": ScriptedBackend({"market_narrator": ["narration"]}),
            "advisors": ScriptedBackend(
                {"advisors": (advisors or [ADVISORS_OK]) * 6}),
            "user_realizer": ScriptedBackend({"user_realizer": user_msgs}),
            "consistency_critic": ScriptedBackend({"consistency_critic": critiques}),
            "coordinator": ScriptedBackend({"coordinator": coords or [OK_COORD] * 6}),
        },
        max_regenerations=max_regenerations,
    )


def test_clean_step_produces_a_valid_record():
    ctx = _ctx()
    rec = _pipeline(["I'll take Amazon."], [OK_CRITIQUE]).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))

    assert rec.step == 1
    assert rec.user_turn.choice == "AMZN"
    assert rec.user_turn.choice_source == "human_ground_truth"
    assert rec.critic.violations == []
    assert rec.critic.n_regenerations == 0
    assert sorted(rec.advisor_panel.utility_advisor.rank) == sorted(CANDS)


def test_advisor_ranks_come_from_the_reference_views():
    ctx = _ctx()
    views = _views(ctx)
    rec = _pipeline(["I'll take Amazon."], [OK_CRITIQUE]).run_step(
        ctx, step=1, mode="realization", references=views)
    assert rec.advisor_panel.utility_advisor.rank == views.utility_rank
    assert rec.advisor_panel.momentum_advisor.rank == views.momentum_rank
    assert rec.advisor_panel.safety_advisor.rank == views.safety_rank


def test_realization_mode_forces_the_recorded_choice():
    ctx = _ctx()
    rec = _pipeline(["Actually I want Tesla."], [OK_CRITIQUE]).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.user_turn.choice == "AMZN"


def test_simulation_mode_keeps_the_model_choice():
    ctx = _ctx()
    rec = _pipeline(["I want Tesla."], [OK_CRITIQUE]).run_step(
        ctx, step=1, mode="simulation", references=_views(ctx))
    assert rec.user_turn.choice == "TSLA"
    assert rec.user_turn.choice_source == "simulated"


def test_critic_rejection_triggers_regeneration():
    ctx = _ctx()
    pipe = _pipeline(
        user_msgs=["My lambda is 0.2 so Amazon.", "I'll take Amazon."],
        critiques=['{"ok": false, "violations": ["hidden parameter leaked"]}',
                   OK_CRITIQUE],
    )
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.critic.n_regenerations == 1
    assert rec.user_turn.msg == "I'll take Amazon."
    # The fault was fixed on retry, so it is not a fault of the turn that was
    # kept. Carrying it forward left good turns looking flagged.
    assert rec.critic.violations == []


def test_coordinator_rejection_alone_also_triggers_regeneration():
    ctx = _ctx()
    pipe = _pipeline(
        user_msgs=["draft one Amazon", "draft two Amazon"],
        critiques=[OK_CRITIQUE, OK_CRITIQUE],
        coords=['{"accept": false, "reason": "tone"}', OK_COORD],
    )
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.critic.n_regenerations == 1
    assert rec.user_turn.msg == "draft two Amazon"


def test_regeneration_is_capped_and_violations_are_kept():
    ctx = _ctx()
    pipe = _pipeline(
        user_msgs=["bad Amazon"] * 6,
        critiques=['{"ok": false, "violations": ["nope"]}'] * 6,
        coords=['{"accept": false, "reason": "retry"}'] * 6,
        max_regenerations=2,
    )
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.critic.n_regenerations == 2
    assert "nope" in rec.critic.violations


def test_onboarding_is_parsed_into_turns():
    ctx = _ctx()
    pipe = _pipeline(
        user_msgs=["advisor: Tell me about work.\nuser: I teach.\n"
                   "advisor: And risk?\nuser: I worry."],
        critiques=[OK_CRITIQUE],
    )
    turns = pipe.run_onboarding(ctx)
    assert [t["role"] for t in turns] == ["advisor", "user", "advisor", "user"]


def test_provenance_records_every_role_call():
    ctx = _ctx()
    rec = _pipeline(["I'll take Amazon."], [OK_CRITIQUE]).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))
    roles_seen = {call.role for call in rec.provenance}
    assert {"market_narrator", "advisors", "user_realizer",
            "consistency_critic", "coordinator"} <= roles_seen


def test_missing_backend_raises():
    with pytest.raises(ValueError, match="missing backends"):
        MultiAgentPipeline(backends={"advisors": ScriptedBackend({"advisors": ["x"]})})


def test_advisors_speaking_symbols_are_retried_then_rewritten():
    ctx = _ctx()
    rec = _pipeline(["I'll take Amazon."], [OK_CRITIQUE],
                    advisors=[ADVISORS_SYMBOLS]).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))

    assert any("advisors" in v for v in rec.critic.violations)
    assert spoken_symbols(
        [rec.advisor_panel.utility_advisor.msg,
         rec.advisor_panel.momentum_advisor.msg,
         rec.advisor_panel.safety_advisor.msg], CANDS) == []
    assert "Tesla" in rec.advisor_panel.utility_advisor.msg


def test_a_user_turn_in_symbols_is_regenerated_even_when_the_critic_accepts():
    # The critic and coordinator both pass it; the name rule is enforced in
    # code, so it must still be regenerated rather than waved through.
    ctx = _ctx()
    rec = _pipeline(["I'll take AMZN.", "I'll take Amazon."],
                    [OK_CRITIQUE, OK_CRITIQUE]).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))

    assert rec.critic.n_regenerations == 1
    assert rec.user_turn.msg == "I'll take Amazon."
    assert rec.critic.violations == []


def test_a_user_turn_that_keeps_leaking_is_rewritten_and_recorded():
    ctx = _ctx()
    rec = _pipeline(["I'll take AMZN."] * 4, [OK_CRITIQUE] * 4,
                    max_regenerations=2).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))

    assert rec.critic.n_regenerations == 2
    assert any("user" in v for v in rec.critic.violations)
    assert spoken_symbols([rec.user_turn.msg], CANDS) == []
    assert rec.user_turn.msg == "I'll take Amazon."


def test_both_arms_give_the_user_realizer_the_same_decision_instruction():
    """The arms differ by architecture only.

    The multi-agent arm once omitted this instruction while the single-agent
    arm included it, which is not an architectural difference -- it made the
    investor hedge and speak in the advisor's voice, and it would have shown up
    in the paired comparison as if the architecture had caused it.
    """
    from conv_finre_plus.generation import roles
    from conv_finre_plus.generation.pipeline_single import _system_for

    for mode in ("realization", "simulation"):
        instruction = roles.decision_instruction(mode)
        assert instruction in _system_for(mode)

        seen = {}
        pipe = _pipeline(["I'll take Amazon."], [OK_CRITIQUE])
        original = pipe._call

        def spy(role, bundle, provenance, salt="", use_cache=True,
            system_override=None, _o=original):
            seen[role] = system_override or roles.system_prompt(role)
            return _o(role, bundle, provenance, salt=salt, use_cache=use_cache,
                      system_override=system_override)

        pipe._call = spy
        ctx = _ctx()
        pipe.run_step(ctx, step=1, mode=mode, references=_views(ctx))
        assert instruction in seen["user_realizer"], mode


def test_the_realization_instruction_asks_for_the_company_name():
    from conv_finre_plus.generation.roles import REALIZATION_DECISION

    lowered = REALIZATION_DECISION.lower()
    assert "company name" in lowered
    assert "ticker symbol itself" not in lowered


def test_the_user_role_is_given_the_panel_that_was_just_written():
    """The rendered dialogue is advice followed by a reply.

    Until the panel was passed through, that reply was generated without it --
    the investor answered advice they had never seen.
    """
    from conv_finre_plus.generation import roles

    seen = {}
    pipe = _pipeline(["I'll take Amazon."], [OK_CRITIQUE])
    original = pipe._call

    def spy(role, bundle, provenance, salt="", use_cache=True,
            system_override=None, _o=original):
        seen[role] = bundle.payload
        return _o(role, bundle, provenance, salt=salt, use_cache=use_cache,
                  system_override=system_override)

    pipe._call = spy
    ctx = _ctx()
    pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))

    advice = seen["user_realizer"]["advice_this_step"]
    assert set(advice) == {"utility_advisor", "momentum_advisor", "safety_advisor"}
    assert "steady" in advice["utility_advisor"]
    # Ranks are the labels the benchmark scores against and must not travel.
    assert "rank" not in json.dumps(seen["user_realizer"])


def test_an_advisor_arguing_off_its_own_ranking_is_recorded():
    """Each advisor is the voice of one reference view.

    Prose that argues for one asset beside a ranking that heads with another
    misrepresents the view the advisor stands for -- which is what happened
    before the ranking head was supplied: the utility advisor named its own top
    asset in under a quarter of steps.
    """
    off = ("utility: I like Amazon here.\n"      # ranking heads with Tesla
           "momentum: Strongest run is Tesla.\n"
           "risk: Calmest name here is Amazon.\n")
    ctx = _ctx()
    rec = _pipeline(["I'll take Amazon."], [OK_CRITIQUE],
                    advisors=[off]).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))
    assert any("utility_advisor argued for Amazon" in v
               for v in rec.critic.violations)
    assert not any("momentum_advisor" in v for v in rec.critic.violations)


def test_advisors_are_told_which_asset_to_argue_for():
    seen = {}
    pipe = _pipeline(["I'll take Amazon."], [OK_CRITIQUE])
    original = pipe._call

    def spy(role, bundle, provenance, salt="", use_cache=True,
            system_override=None, _o=original):
        seen.setdefault(role, bundle.payload)
        return _o(role, bundle, provenance, salt=salt, use_cache=use_cache,
                  system_override=system_override)

    pipe._call = spy
    ctx = _ctx()
    views = _views(ctx)
    pipe.run_step(ctx, step=1, mode="realization", references=views)
    picks = seen["advisors"]["your_pick"]
    assert picks["utility_advisor"] == company_name(views.utility_rank[0])
    assert picks["safety_advisor"] == company_name(views.safety_rank[0])


def test_a_fault_that_survives_every_retry_is_recorded():
    ctx = _ctx()
    pipe = _pipeline(
        user_msgs=["My lambda is 0.2 so Amazon."] * 4,
        critiques=['{"ok": false, "violations": ["hidden parameter leaked"]}'] * 4,
        max_regenerations=2,
    )
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.critic.n_regenerations == 2
    assert "hidden parameter leaked" in rec.critic.violations


def test_a_turn_that_never_names_its_choice_is_regenerated():
    """"I've seen this bank hold steady" settles on JPMorgan and reads well,
    but the dataset is scored by which asset the turn names."""
    ctx = _ctx()
    pipe = _pipeline(
        user_msgs=["That bank has held steady all week, so I'm staying put.",
                   "I'll take Amazon."],
        critiques=[OK_CRITIQUE, OK_CRITIQUE],
    )
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.critic.n_regenerations == 1
    assert rec.user_turn.msg == "I'll take Amazon."
    assert rec.critic.violations == []


def test_the_verifier_is_cached_and_uses_the_cheap_backend():
    """Reading a line is a classification, and it fires on nearly every line.

    Sending 2,862 of 2,898 advisor lines to the panel's own model, uncached,
    made a re-run of an already-cached batch slower than generating it.
    """
    from conv_finre_plus.common.cache import ContentCache
    import tempfile

    class Counting:
        name = "counting"
        model = "counting"

        def __init__(self, reply):
            self.reply = reply
            self.calls = 0

        def generate(self, system_prompt, user_prompt):
            self.calls += 1
            return self.reply

    cache = ContentCache(tempfile.mkdtemp())
    cheap = Counting('{"pick": "Amazon"}')
    verifier = AdviceVerifier(cheap, CANDS, cache=cache)

    line = "Tesla looks strong but Amazon is the balanced call."
    assert verifier.recommended(line) == "AMZN"
    assert cheap.calls == 1
    assert verifier.recommended(line) == "AMZN"
    assert cheap.calls == 1, "a second read of the same line must come from cache"

    # A line naming one asset never reaches the model at all.
    assert verifier.recommended("Amazon is the call.") == "AMZN"
    assert cheap.calls == 1
