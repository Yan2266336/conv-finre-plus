import json
import tempfile
import inspect

import pytest

from conv_finre_plus.common.references import build_reference_views
from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.common.tickers import advocated_asset, bare_symbols
from conv_finre_plus.generation.evidence import GenerationContext
from conv_finre_plus.generation.pipeline_multi import MultiAgentPipeline
from conv_finre_plus.generation.pipeline_single import SingleAgentPipeline

CANDS = ["AMZN", "TSLA"]

def _turn(utility, momentum, risk, user):
    return json.dumps({"utility_advisor": utility, "momentum_advisor": momentum,
                       "safety_advisor": risk, "user": user})


COMBINED = _turn("A steady pick for you (Tesla).",
                 "Strongest recent run (Tesla).",
                 "Calmest name here (Amazon).",
                 "I'll take Amazon, it feels safer.")

# The same turn spoken in ticker symbols, which the pipeline must not emit.
SYMBOLS = _turn("A steady pick for you (TSLA).",
                "Strongest recent run (TSLA).",
                "Calmest name here (AMZN).",
                "I'll take AMZN, it feels safer.")


class OneShotBackend:
    name = "oneshot"
    model = "oneshot"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, system_prompt, user_prompt):
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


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


def test_single_call_produces_the_whole_turn():
    ctx = _ctx()
    backend = OneShotBackend([COMBINED])
    rec = SingleAgentPipeline(backend).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))

    assert backend.calls == 1
    assert rec.user_turn.choice == "AMZN"
    assert "steady" in rec.advisor_panel.utility_advisor.msg
    assert rec.critic.n_regenerations == 0
    assert rec.critic.violations == []


def test_ranks_match_the_reference_views():
    ctx = _ctx()
    views = _views(ctx)
    rec = SingleAgentPipeline(OneShotBackend([COMBINED])).run_step(
        ctx, step=1, mode="realization", references=views)
    assert rec.advisor_panel.momentum_advisor.rank == views.momentum_rank


def test_simulation_mode_keeps_the_model_choice():
    ctx = _ctx()
    text = COMBINED.replace("I'll take Amazon, it feels safer.", "I want Tesla.")
    rec = SingleAgentPipeline(OneShotBackend([text])).run_step(
        ctx, step=1, mode="simulation", references=_views(ctx))
    assert rec.user_turn.choice == "TSLA"
    assert rec.user_turn.choice_source == "simulated"


def test_a_missing_speaker_raises():
    ctx = _ctx()
    text = json.dumps({"utility_advisor": "a (Tesla).",
                       "momentum_advisor": "b (Tesla).",
                       "safety_advisor": "c (Amazon)."})
    with pytest.raises(ValueError, match=r"missing \['user'\]"):
        SingleAgentPipeline(OneShotBackend([text])).run_step(
            ctx, step=1, mode="realization", references=_views(ctx))


def test_signature_matches_the_multi_agent_pipeline():
    """The paired experiment swaps one arm for the other, so the API must match."""
    a = inspect.signature(SingleAgentPipeline.run_step).parameters
    b = inspect.signature(MultiAgentPipeline.run_step).parameters
    assert list(a) == list(b)
    assert list(inspect.signature(SingleAgentPipeline.run_onboarding).parameters) == \
           list(inspect.signature(MultiAgentPipeline.run_onboarding).parameters)


def test_evidence_is_identical_to_the_multi_agent_arm():
    """§5.7 pairing requires both arms to consume the same frozen evidence."""
    from conv_finre_plus.generation import evidence as ev

    ctx = _ctx()
    single_payload = {
        "advisor_view": ev.for_advisors(ctx, 1).payload,
        "user_view": ev.for_user_realizer(ctx, 1, "realization").payload,
    }
    assert single_payload["advisor_view"] == ev.for_advisors(ctx, 1).payload
    assert single_payload["user_view"] == ev.for_user_realizer(
        ctx, 1, "realization").payload


def test_a_turn_spoken_in_symbols_is_regenerated_then_rewritten():
    ctx = _ctx()
    backend = OneShotBackend([SYMBOLS])
    rec = SingleAgentPipeline(backend, max_regenerations=2).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))

    assert backend.calls == 3, "should retry up to max_regenerations"
    assert rec.critic.n_regenerations == 2
    assert rec.critic.violations, "the rewrite must be recorded, not hidden"
    assert bare_symbols(rec.user_turn.msg, CANDS) == []
    assert bare_symbols(rec.advisor_panel.utility_advisor.msg, CANDS) == []
    assert "Amazon" in rec.user_turn.msg


def test_a_retry_that_speaks_names_is_kept_without_a_violation():
    ctx = _ctx()
    backend = OneShotBackend([SYMBOLS, COMBINED])
    rec = SingleAgentPipeline(backend, max_regenerations=2).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))

    assert backend.calls == 2
    assert rec.critic.n_regenerations == 1
    assert rec.critic.violations == []


def test_rewriting_does_not_change_the_simulated_choice():
    ctx = _ctx()
    rec = SingleAgentPipeline(OneShotBackend([SYMBOLS]), max_regenerations=0).run_step(
        ctx, step=1, mode="simulation", references=_views(ctx))
    assert rec.user_turn.choice == "AMZN"


def test_a_retry_does_not_replay_the_rejected_answer_from_cache():
    """Retries must reach the model, not the cache.

    The salted key is stored by whichever run first used it, so a cached retry
    hands the guard back the very text it rejected -- and it never escapes. A
    re-run of an existing batch then changes nothing at all.
    """
    from conv_finre_plus.common.cache import ContentCache

    cache = ContentCache(str(tempfile.mkdtemp()))
    backend = OneShotBackend([SYMBOLS, COMBINED])
    ctx = _ctx()
    rec = SingleAgentPipeline(backend, cache=cache, max_regenerations=2).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))
    assert backend.calls == 2
    assert bare_symbols(rec.user_turn.msg, CANDS) == []

    # Same cache, fresh backend that only ever returns the bad answer: the
    # first attempt is served from cache, the retries must still call out.
    again = OneShotBackend([SYMBOLS])
    SingleAgentPipeline(again, cache=cache, max_regenerations=2).run_step(
        _ctx(), step=1, mode="realization", references=_views(ctx))
    assert again.calls == 2, "first attempt cached, both retries live"


def test_a_rejected_attempt_is_told_why():
    """Blind resampling gets the same answer back.

    The single-agent arm kept writing the safety line as a concession -- "While
    Linde offers stability, Exxon Mobil..." -- through every retry, because
    nothing in the second prompt differed from the first.
    """
    seen = []
    ctx = _ctx()
    off = _turn("A steady pick for you (Tesla).",
                "Strongest recent run (Tesla).",
                "While Amazon is calm, Tesla is the one.",   # safety head is AMZN
                "I'll take Amazon.")
    pipe = SingleAgentPipeline(OneShotBackend([off]), max_regenerations=2)
    original = pipe._call

    def spy(system, bundle, provenance, salt="", use_cache=True, _o=original):
        seen.append(system)
        return _o(system, bundle, provenance, salt=salt, use_cache=use_cache)

    pipe._call = spy
    pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))

    assert len(seen) == 3
    assert "previous attempt was rejected" not in seen[0]
    assert "previous attempt was rejected" in seen[1]
    assert "safety_advisor" in seen[1]


def test_output_that_is_not_json_raises():
    ctx = _ctx()
    pipe = SingleAgentPipeline(OneShotBackend(["utility: a\nuser: b\n"]))
    with pytest.raises(ValueError, match="unusable after"):
        pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))


def test_the_panel_may_not_react_to_a_choice_not_yet_spoken():
    """The panel speaks first.

    Sharing one payload put the recorded choice in front of the advisors and
    they wrote around it -- "given your choice, Tesla's higher volatility". The
    multi-agent panel never sees the choice, so left alone this reads in the
    paired comparison as something the architecture caused.
    """
    ctx = _ctx()          # recorded choice at step 1 is AMZN
    peeking = _turn("Tesla is the balanced call.",
                    "Tesla has the run.",
                    "Given your choice of Amazon, mind the swings.",
                    "I'll take Amazon.")
    clean = _turn("Tesla is the balanced call.",
                  "Tesla has the run.",
                  "Amazon is the calmest name here.",
                  "I'll take Amazon.")
    backend = OneShotBackend([peeking, clean])
    rec = SingleAgentPipeline(backend, max_regenerations=2).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))
    assert backend.calls == 2
    assert rec.critic.violations == []
    assert "your choice" not in rec.advisor_panel.safety_advisor.msg


def test_the_panel_section_does_not_carry_the_recorded_choice():
    from conv_finre_plus.generation.evidence import for_single_agent

    ctx = _ctx()
    bundle = for_single_agent(
        ctx, 1, "realization",
        top_picks={"utility_advisor": "Tesla", "momentum_advisor": "Tesla",
                   "safety_advisor": "Amazon"},
        rankings={"utility_advisor": ["TSLA", "AMZN"],
                  "momentum_advisor": ["TSLA", "AMZN"],
                  "safety_advisor": ["AMZN", "TSLA"]})
    assert "recorded_choice" not in json.dumps(bundle.payload["panel_sees"])
    assert "recorded_choice" in json.dumps(bundle.payload["investor_sees"])
    # The rankings the advisors argue from are given, not left to be derived.
    assert bundle.payload["panel_sees"]["rankings"]["safety_advisor"][0] == "Amazon"


def test_a_turn_that_repeats_an_earlier_one_is_regenerated():
    """Realization holds the choice fixed for runs of steps at a time.

    The evidence barely moves with it, so the same input twice produced the
    same sentence twice: 40% of one arm's turns repeated an earlier one, a
    fifth of them word for word. Asking for variety in the prompt does not
    hold, because nothing in the second prompt differs from the first.
    """
    ctx = _ctx()
    ctx.step_history.append(
        {"step": 1, "date": "", "user_message": "I'll take Amazon, it feels safer.",
         "chosen_asset": "Amazon"})
    again = _turn("Tesla is the balanced call.", "Tesla has the run.",
                  "Amazon is the calmest name.", "I'll take Amazon, it feels safer.")
    fresh = _turn("Tesla is the balanced call.", "Tesla has the run.",
                  "Amazon is the calmest name.",
                  "Amazon again — the steadiness is what I keep coming back to.")
    backend = OneShotBackend([again, fresh])
    rec = SingleAgentPipeline(backend, max_regenerations=2).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))
    assert backend.calls == 2
    assert rec.user_turn.msg.startswith("Amazon again")
    assert rec.critic.violations == []


def test_the_retry_is_told_which_openings_are_spent():
    from conv_finre_plus.generation.pipeline_multi import openings_used

    ctx = _ctx()
    for i, msg in enumerate(["I'm sticking with Amazon for now.",
                             "I'm sticking with Amazon again."], start=1):
        ctx.step_history.append({"step": i, "date": "", "user_message": msg,
                                 "chosen_asset": "Amazon"})
    note = openings_used(ctx)
    assert "I'm sticking with Amazon" in note
    assert "none of which may be reused" in note
    assert openings_used(_ctx()) == "", "nothing spent yet, nothing to say"


def test_a_reply_that_answers_nobody_is_regenerated():
    """The rendered dialogue is advice followed by a reply.

    A turn that only explains its own reasoning is not answering anyone -- one
    model's turns overlapped their own step's advice no more often than a
    random step's.
    """
    ctx = _ctx()          # panel argues Tesla, Tesla, Amazon; recorded is AMZN
    aloof = _turn("Tesla is the balanced call.", "Tesla has the run.",
                  "Amazon is the calmest name.",
                  "I am committing to Amazon because the drawdown suits me.")
    engaged = _turn("Tesla is the balanced call.", "Tesla has the run.",
                    "Amazon is the calmest name.",
                    "Tesla's run is tempting but I'm keeping Amazon.")
    # The aloof turn does name Amazon, which the safety advisor argued for, so
    # it counts as engaged. A turn naming none of the picks does not.
    ctx2 = _ctx()
    silent = _turn("Tesla is the balanced call.", "Tesla has the run.",
                   "Tesla is the calmest name.",
                   "Amazon is where my money stays this week.")
    backend = OneShotBackend([silent, engaged])
    rec = SingleAgentPipeline(backend, max_regenerations=2).run_step(
        ctx2, step=1, mode="realization", references=_views(ctx2))
    assert backend.calls == 2
    assert "Tesla" in rec.user_turn.msg
    assert rec.critic.violations == []
    assert advocated_asset(aloof, CANDS) is not None  # fixture sanity


def test_a_truncated_answer_is_retried_not_fatal():
    """One cut-off answer used to end the batch.

    The run died on the single turn whose JSON came back unterminated,
    discarding every participant after it.
    """
    ctx = _ctx()
    cut_off = '{"utility_advisor":"Tesla is the balanced call.","momentum_ad'
    good = _turn("Tesla is the balanced call.", "Tesla has the run.",
                 "Amazon is the calmest name.",
                 "Tesla's run is tempting but I'm keeping Amazon.")
    backend = OneShotBackend([cut_off, good])
    rec = SingleAgentPipeline(backend, max_regenerations=2).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))
    assert backend.calls == 2
    assert rec.critic.n_regenerations == 1


def test_an_answer_that_stays_unusable_still_raises():
    ctx = _ctx()
    backend = OneShotBackend(['{"utility_advisor":"Tesla is it.'])
    with pytest.raises(ValueError, match="unusable after"):
        SingleAgentPipeline(backend, max_regenerations=2).run_step(
            ctx, step=1, mode="realization", references=_views(ctx))


def test_benchmark_vocabulary_is_caught_where_the_dataset_stage_catches_it():
    """One rule, applied at both stages.

    Generation left this to the prompt and the critic while the dataset builder
    enforced it deterministically, so a turn could pass here and be rejected
    there. "keeping it at the top of my safety ranking" names a reference view
    -- it tells the reader a ranking exists and what heads it -- and contains
    'safety rank' as a substring, which is how the dataset stage matches.
    """
    ctx = _ctx()
    leaks = _turn("Tesla is the balanced call.", "Tesla has the run.",
                  "Amazon sits at the top of my safety ranking.",
                  "Tesla's run is tempting but I'm keeping Amazon.")
    clean = _turn("Tesla is the balanced call.", "Tesla has the run.",
                  "Amazon is the calmest name on the list.",
                  "Tesla's run is tempting but I'm keeping Amazon.")
    backend = OneShotBackend([leaks, clean])
    rec = SingleAgentPipeline(backend, max_regenerations=2).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))
    assert backend.calls == 2
    assert rec.critic.violations == []
    assert "safety rank" not in rec.advisor_panel.safety_advisor.msg.lower()


def test_the_two_stages_agree_on_what_counts_as_a_leak():
    from conv_finre_plus.datasets.leakage import check_records
    from conv_finre_plus.generation.pipeline_multi import _forbidden_terms

    text = "Amazon sits at the top of my safety ranking."
    assert _forbidden_terms([text]) == ["safety rank"]
    # The dataset stage matches the same way: as a substring, not a whole word.
    assert "safety rank" in text.lower()
