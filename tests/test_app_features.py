"""Unit tests for pure-pandas Group A application features (src/features/app_features.py)."""

import numpy as np
import pandas as pd
import pytest

from src.features.app_features import build_app_features


def _sample_app_df() -> pd.DataFrame:
    return pd.DataFrame({
        "SK_ID_CURR": [1001, 1002],
        "TARGET": [0, 1],
        "CODE_GENDER": ["F", "M"],
        "NAME_FAMILY_STATUS": ["Married", "Single / not married"],
        "CNT_CHILDREN": [2, 0],
        "AMT_INCOME_TOTAL": [100_000.0, 50_000.0],
        "AMT_CREDIT": [300_000.0, 100_000.0],
        "AMT_ANNUITY": [15_000.0, 10_000.0],
        "AMT_GOODS_PRICE": [270_000.0, 90_000.0],
        "DAYS_BIRTH": [-14610, -21915],
        "DAYS_EMPLOYED": [-1461, 365243],
        "EXT_SOURCE_1": [0.5, np.nan],
        "EXT_SOURCE_2": [0.7, np.nan],
        "EXT_SOURCE_3": [0.6, np.nan],
        "NAME_EDUCATION_TYPE": ["Higher education", "XNA"],
        "NAME_INCOME_TYPE": ["Working", "Pensioner"],
        "REGION_RATING_CLIENT_W_CITY": [2, 3],
        "AMT_REQ_CREDIT_BUREAU_HOUR": [0.0, np.nan],
        "AMT_REQ_CREDIT_BUREAU_DAY": [0.0, np.nan],
        "AMT_REQ_CREDIT_BUREAU_WEEK": [1.0, np.nan],
        "AMT_REQ_CREDIT_BUREAU_MON": [0.0, np.nan],
        "AMT_REQ_CREDIT_BUREAU_QRT": [2.0, np.nan],
        "AMT_REQ_CREDIT_BUREAU_YEAR": [1.0, np.nan],
    })


def test_app_features_hand_calculated_values_and_schema() -> None:
    """Verify exact hand-calculated Group A ratios and output schema."""
    out = build_app_features(_sample_app_df())
    assert len(out) == 2
    assert out.columns[0] == "SK_ID_CURR"

    r0 = out.iloc[0]
    assert r0["CREDIT_INCOME_RATIO"] == pytest.approx(3.0)
    assert r0["ANNUITY_INCOME_RATIO"] == pytest.approx(0.15)
    assert r0["GOODS_CREDIT_RATIO"] == pytest.approx(0.9)
    assert r0["CREDIT_TERM"] == pytest.approx(20.0)
    assert r0["AGE_YEARS"] == pytest.approx(40.0, abs=1e-4)
    assert r0["EMPLOYED_AGE_RATIO"] == pytest.approx(0.1, abs=1e-4)
    assert r0["FLAG_DAYS_EMPLOYED_ANOM"] == 0
    assert r0["EXT_SOURCE_MEAN"] == pytest.approx(0.6)
    assert r0["EXT_SOURCE_MIN"] == pytest.approx(0.5)
    assert r0["BUREAU_INQUIRIES_12M"] == pytest.approx(4.0)


def test_app_features_thin_file_nulls_and_raw_vs_silver_parity() -> None:
    """Verify thin-file NaNs are preserved and raw CSV matches Silver-cleaned input."""
    raw_df = _sample_app_df()
    silver_df = raw_df.drop(columns=["TARGET"]).copy()
    silver_df.loc[silver_df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan
    silver_df["FLAG_DAYS_EMPLOYED_ANOM"] = [0, 1]

    out_raw = build_app_features(raw_df)
    out_silver = build_app_features(silver_df)
    pd.testing.assert_frame_equal(out_raw, out_silver)

    r1 = out_raw.iloc[1]
    assert r1["FLAG_DAYS_EMPLOYED_ANOM"] == 1
    assert pd.isna(r1["EMPLOYED_AGE_RATIO"])
    assert pd.isna(r1["EXT_SOURCE_MEAN"])
    assert pd.isna(r1["EXT_SOURCE_MIN"])
    assert pd.isna(r1["BUREAU_INQUIRIES_12M"])
    assert pd.isna(r1["NAME_EDUCATION_TYPE"])


def test_app_features_excludes_target_and_protected_attributes() -> None:
    """Verify TARGET and protected attributes never appear in Group A output."""
    out = build_app_features(_sample_app_df())
    forbidden = {"TARGET", "CODE_GENDER", "NAME_FAMILY_STATUS", "CNT_CHILDREN"}
    assert forbidden.isdisjoint(set(out.columns))


def test_app_features_stateless_row_invariance() -> None:
    """Verify L5: mutating row 2 leaves row 1's features bit-for-bit identical."""
    df1 = _sample_app_df()
    df2 = _sample_app_df()
    df2.loc[1, ["AMT_INCOME_TOTAL", "AMT_CREDIT", "EXT_SOURCE_2"]] = [999_999.0, 1.0, 0.99]

    out1 = build_app_features(df1).iloc[[0]]
    out2 = build_app_features(df2).iloc[[0]]
    pd.testing.assert_frame_equal(out1, out2)


def test_app_features_rejects_missing_cols_or_duplicate_ids() -> None:
    """Verify missing required columns or duplicate SK_ID_CURR raise ValueError."""
    df = _sample_app_df()
    with pytest.raises(ValueError, match="Missing required application columns"):
        build_app_features(df.drop(columns=["AMT_CREDIT"]))

    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="SK_ID_CURR"):
        build_app_features(dup_df)
