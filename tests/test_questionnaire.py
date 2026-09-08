import pandas as pd
import pytest

from conv_finre_plus.common.questionnaire import (
    COLUMN_ALIASES,
    RISK_ITEMS,
    encode_risk_features,
    load_questionnaire,
    normalize_name,
    profile_dict,
)

XLSX = "data/questionnaires/IR Stock Questionaires (Responses).xlsx"


@pytest.fixture(scope="module")
def df():
    return load_questionnaire(XLSX)


def test_risk_items_are_the_five_spec_items():
    assert RISK_ITEMS == (
        "risk_attitude",
        "crash_reaction",
        "emergency_fund",
        "financial_literacy",
        "investment_experience",
    )


def test_questionnaire_loads_with_a_name_column(df):
    assert "Name" in df.columns
    assert len(df) >= 10


def test_every_risk_item_alias_resolves_to_a_real_column(df):
    for item in RISK_ITEMS:
        assert COLUMN_ALIASES[item] in df.columns, item


def test_normalize_name_collapses_whitespace_and_case():
    assert normalize_name("  Ada   PLACEHOLDER ") == "ada placeholder"


def test_encode_risk_features_is_in_unit_interval(df):
    feats = encode_risk_features(df)
    assert list(feats.columns) == list(RISK_ITEMS)
    assert len(feats) == len(df)
    assert feats.min().min() >= 0.0
    assert feats.max().max() <= 1.0
    assert not feats.isna().any().any()


def test_no_answer_in_the_real_data_is_left_unmatched(df):
    """Hard gate: the ordinal keyword table must cover every observed option."""
    assert encode_risk_features(df).attrs["unmatched"] == []


def test_encode_risk_features_orders_known_answers():
    frame = pd.DataFrame(
        {
            COLUMN_ALIASES["risk_attitude"]: [
                "We are very risk averse.",
                "We would like to make minimal gain or gain less than inflation "
                "to limit our potential loss.",
                "We want to preserve our capital but we do not mind accepting "
                "some small price fluctuation to enhance the potential return.",
                "We are fairly cautious but are willing to assume some risks to "
                "enhance the potential return of our investment.",
            ]
        }
    )
    scores = encode_risk_features(frame)["risk_attitude"].tolist()
    assert scores == sorted(scores)
    assert scores[0] == 0.0 and scores[-1] == 1.0


def test_dash_variants_are_folded():
    """The spreadsheet uses en-dashes; hyphens must encode identically."""
    col = COLUMN_ALIASES["emergency_fund"]
    en = encode_risk_features(pd.DataFrame({col: ["3–6 months"]}))
    hy = encode_risk_features(pd.DataFrame({col: ["3-6 months"]}))
    assert en["emergency_fund"].iloc[0] == hy["emergency_fund"].iloc[0]
    assert en.attrs["unmatched"] == []


def test_unknown_answer_is_recorded_and_filled():
    col = COLUMN_ALIASES["risk_attitude"]
    feats = encode_risk_features(
        pd.DataFrame({col: ["We are very risk averse.", "something nobody wrote"]})
    )
    assert len(feats.attrs["unmatched"]) == 1
    assert not feats["risk_attitude"].isna().any()


def test_profile_dict_returns_plain_python_types(df):
    profile = profile_dict(df.iloc[0])
    assert isinstance(profile, dict)
    assert all(isinstance(k, str) for k in profile)
