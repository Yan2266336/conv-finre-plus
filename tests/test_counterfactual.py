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
