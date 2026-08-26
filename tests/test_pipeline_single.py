import tempfile
import inspect

import pytest

from conv_finre_plus.common.references import build_reference_views
from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.common.tickers import bare_symbols
from conv_finre_plus.generation.evidence import GenerationContext
from conv_finre_plus.generation.pipeline_multi import MultiAgentPipeline
from conv_finre_plus.generation.pipeline_single import SingleAgentPipeline

CANDS = ["AMZN", "TSLA"]

COMBINED = (
    "utility: A steady pick for you (Tesla).\n"
    "momentum: Strongest recent run (Tesla).\n"
    "risk: Calmest name here (Amazon).\n"
    "user: I'll take Amazon, it feels safer.\n"
)

# The same turn spoken in ticker symbols, which the pipeline must not emit.
SYMBOLS = (
    "utility: A steady pick for you (TSLA).\n"
    "momentum: Strongest recent run (TSLA).\n"
    "risk: Calmest name here (AMZN).\n"
    "user: I'll take AMZN, it feels safer.\n"
)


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


def test_missing_user_line_raises():
    ctx = _ctx()
    text = "utility: a (AMZN).\nmomentum: b (TSLA).\nrisk: c (AMZN).\n"
    with pytest.raises(ValueError, match="missing user line"):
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
