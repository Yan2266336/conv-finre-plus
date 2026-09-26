import pytest

from conv_finre_plus.common.questionnaire import RISK_ITEMS
from conv_finre_plus.datasets.counterfactual import (
    INTERVENTIONS,
    apply_intervention,
    expected_direction,
    intervened_questionnaire_score,
)

BASE = {item: 0.5 for item in RISK_ITEMS}


def test_interventions_cover_the_six_paired_arms():
    assert set(INTERVENTIONS) == {
        "vol_tol_up", "vol_tol_down", "dd_aversion_up", "dd_aversion_down",
        "horizon_up", "horizon_down",
    }


def test_every_intervention_targets_a_real_risk_item():
    for name, (item, _) in INTERVENTIONS.items():
        assert item in RISK_ITEMS, name


def test_intervention_changes_exactly_one_item():
    out = apply_intervention(BASE, "vol_tol_up")
    assert [k for k in RISK_ITEMS if out[k] != BASE[k]] == ["risk_attitude"]


def test_up_and_down_move_in_opposite_directions():
    up = apply_intervention(BASE, "vol_tol_up")["risk_attitude"]
    down = apply_intervention(BASE, "vol_tol_down")["risk_attitude"]
    assert up > BASE["risk_attitude"] > down


def test_scores_stay_inside_the_unit_interval():
    for name in INTERVENTIONS:
        for level in (0.0, 0.5, 1.0):
            out = apply_intervention({i: level for i in RISK_ITEMS}, name)
            assert all(0.0 <= v <= 1.0 for v in out.values()), (name, level)


def test_drawdown_aversion_up_makes_the_user_more_conservative():
    out = apply_intervention(BASE, "dd_aversion_up")
    assert out["crash_reaction"] < BASE["crash_reaction"]
    assert expected_direction("dd_aversion_up") == -1


def test_expected_directions():
    assert expected_direction("vol_tol_up") == 1
    assert expected_direction("vol_tol_down") == -1
    assert expected_direction("dd_aversion_down") == 1
    assert expected_direction("horizon_up") == 1
    assert expected_direction("horizon_down") == -1


def test_none_is_the_identity():
    assert apply_intervention(BASE, "none") == BASE
    assert expected_direction("none") == 0


def test_unknown_intervention_raises():
    with pytest.raises(ValueError, match="unknown intervention"):
        apply_intervention(BASE, "make_them_rich")


def test_questionnaire_score_moves_with_the_expected_direction():
    base_score = intervened_questionnaire_score(BASE, "none")
    assert (intervened_questionnaire_score(BASE, "vol_tol_up") > base_score
            > intervened_questionnaire_score(BASE, "vol_tol_down"))


def test_paired_arms_are_symmetric_around_the_baseline():
    """Paired design: up and down must be equidistant from the base score."""
    base = intervened_questionnaire_score(BASE, "none")
    up = intervened_questionnaire_score(BASE, "vol_tol_up")
    down = intervened_questionnaire_score(BASE, "vol_tol_down")
    assert (up - base) == pytest.approx(base - down)


# ---- structured profile in the prompt ---------------------------------------
# An intervention has to reach the model to be measured. The profile is shown
# as a structured block; the paired control ("profile") shows the same block
# with the participant's real values, so the only difference between an arm
# and its control is the one edited line.

from conv_finre_plus.common.schemas import SnapshotEntry
from conv_finre_plus.datasets.instructions import build_step_instruction
from conv_finre_plus.datasets.counterfactual import profile_block, applied_shift

SCORES = {"risk_attitude": 1/3, "crash_reaction": 2/3, "emergency_fund": 0.4,
          "financial_literacy": 0.5, "investment_experience": 0.2}


def _instruction(profile=None):
    snap = {t: SnapshotEntry(mu=.01, var=.02, mdd=.03, ret_7d=.02, vol=.1,
                             current_price=100., price_trend=[1.] * 7)
            for t in ("AMZN", "TSLA")}
    return build_step_instruction(snap, ["AMZN", "TSLA"], 3, "2026-01-01", "full",
                                  profile=profile)["content"]


def test_no_profile_leaves_the_instruction_untouched():
    """Every existing dataset must rebuild byte for byte."""
    assert "questionnaire profile" not in _instruction().lower()


def test_the_control_shows_the_real_values():
    text = _instruction(profile_block(SCORES, "profile"))
    assert "Risk attitude" in text and "0.33" in text and "0.67" in text


def test_an_intervention_changes_exactly_one_line_of_the_block():
    control = profile_block(SCORES, "profile").splitlines()
    edited = profile_block(SCORES, "vol_tol_up").splitlines()
    changed = [(a, b) for a, b in zip(control, edited) if a != b]
    assert len(changed) == 1
    assert "Risk attitude" in changed[0][1] and "0.67" in changed[0][1]


def test_every_scale_says_what_its_ends_mean():
    for line in profile_block(SCORES, "profile").splitlines()[1:]:
        assert "0 =" in line and "1 =" in line, line


def test_a_clipped_shift_is_reported_as_no_change():
    at_top = dict(SCORES, risk_attitude=1.0)
    s = applied_shift(at_top, "vol_tol_up")
    assert s["item"] == "risk_attitude" and s["delta"] == 0.0 and s["noop"]
    s = applied_shift(SCORES, "vol_tol_up")
    assert abs(s["delta"] - 0.34) < 1e-9 and not s["noop"]


def test_the_control_is_neither_an_edit_nor_a_direction():
    assert expected_direction("profile") == 0
    assert apply_intervention(SCORES, "profile") == SCORES
    assert applied_shift(SCORES, "profile")["delta"] == 0.0


def test_scale_ends_use_the_survey_s_own_extreme_answers():
    """The top risk-attitude answer in the survey is 'fairly cautious but willing
    to assume some risks', not a risk-seeking one. Labelling that end as
    comfortable with risk would tell the model the scale reaches further than
    the questionnaire does, and misstate what 'vol_tol_up' means."""
    line = next(l for l in profile_block(SCORES, "profile").splitlines()
                if l.startswith("- Risk attitude"))
    assert "very risk averse" in line and "fairly cautious" in line
    assert "comfortable taking risk" not in line
