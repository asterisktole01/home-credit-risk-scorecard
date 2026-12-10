"""Pure-pandas stateless Group A application feature builder (shared by Gold ETL and API)."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.bronze import load_config

REQUIRED_BASE_COLS: tuple[str, ...] = (
    "SK_ID_CURR",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "REGION_RATING_CLIENT_W_CITY",
)


def validate_application_columns(app_df: pd.DataFrame, inquiry_cols: list[str]) -> None:
    """Validate required application input columns and unique SK_ID_CURR grain."""
    required = set(REQUIRED_BASE_COLS) | set(inquiry_cols)
    missing = sorted(required - set(app_df.columns))
    if missing:
        raise ValueError(f"Missing required application columns: {missing}")
    if app_df["SK_ID_CURR"].isna().any() or not app_df["SK_ID_CURR"].is_unique:
        raise ValueError("SK_ID_CURR must be non-null and unique in application input")


def build_app_features(
    app_df: pd.DataFrame,
    config_path: Path = Path("conf/config.yaml"),
) -> pd.DataFrame:
    """Compute deterministic, row-scoped Group A application features in pure pandas.

    Works identically on Silver ``application_*`` Parquet tables (where ``DAYS_EMPLOYED``
    sentinel ``365243`` was already converted to ``NaN`` alongside ``FLAG_DAYS_EMPLOYED_ANOM``)
    and on raw uploaded ``application`` CSVs in FastAPI/Gradio.
    """
    cfg = load_config(config_path)
    feat_cfg = cfg["features"]
    id_col = str(cfg["split"]["id_col"])
    target_col = str(cfg["split"]["stratify_col"])
    protected_cols = set(cfg["fairness"]["protected_attributes"])

    inquiry_cols: list[str] = list(feat_cfg["bureau_inquiry_cols"])
    app_feature_cols: list[str] = list(feat_cfg["application"])
    sentinel = int(feat_cfg["days_employed_sentinel"])
    days_per_year = float(feat_cfg["days_per_year"])

    validate_application_columns(app_df, inquiry_cols)

    out = pd.DataFrame({id_col: app_df[id_col].astype("int64")}, index=app_df.index)

    income = pd.to_numeric(app_df["AMT_INCOME_TOTAL"], errors="coerce")
    credit = pd.to_numeric(app_df["AMT_CREDIT"], errors="coerce")
    annuity = pd.to_numeric(app_df["AMT_ANNUITY"], errors="coerce")
    goods = pd.to_numeric(app_df["AMT_GOODS_PRICE"], errors="coerce")

    pos_income = income.where(income > 0.0, np.nan)
    pos_credit = credit.where(credit > 0.0, np.nan)
    pos_annuity = annuity.where(annuity > 0.0, np.nan)

    raw_days_emp = pd.to_numeric(app_df["DAYS_EMPLOYED"], errors="coerce")
    is_raw_sentinel = raw_days_emp == sentinel
    if "FLAG_DAYS_EMPLOYED_ANOM" in app_df.columns:
        prev_flag = pd.to_numeric(app_df["FLAG_DAYS_EMPLOYED_ANOM"], errors="coerce").fillna(0)
        anom_flag = ((prev_flag.astype("int64") == 1) | is_raw_sentinel).astype("int64")
    else:
        anom_flag = is_raw_sentinel.astype("int64")

    clean_days_emp = raw_days_emp.where((raw_days_emp != sentinel) & (raw_days_emp <= 0.0), np.nan)
    days_birth = pd.to_numeric(app_df["DAYS_BIRTH"], errors="coerce")
    age_years = (-days_birth / days_per_year).where(days_birth < 0.0, np.nan)
    employed_years = -clean_days_emp / days_per_year

    out["CREDIT_INCOME_RATIO"] = credit / pos_income
    out["ANNUITY_INCOME_RATIO"] = annuity / pos_income
    out["GOODS_CREDIT_RATIO"] = goods / pos_credit
    out["CREDIT_TERM"] = credit / pos_annuity
    out["EMPLOYED_AGE_RATIO"] = employed_years / age_years
    out["FLAG_DAYS_EMPLOYED_ANOM"] = anom_flag
    out["AGE_YEARS"] = age_years

    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    for col in ext_cols:
        out[col] = pd.to_numeric(app_df[col], errors="coerce").astype("float64")
    out["EXT_SOURCE_MEAN"] = out[ext_cols].mean(axis=1)
    out["EXT_SOURCE_MIN"] = out[ext_cols].min(axis=1)

    for cat_col in ("NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE"):
        s = app_df[cat_col].astype("string")
        out[cat_col] = s.where(s != "XNA", pd.NA)

    out["REGION_RATING_CLIENT_W_CITY"] = pd.to_numeric(
        app_df["REGION_RATING_CLIENT_W_CITY"], errors="coerce"
    ).astype("float64")

    inq_df = app_df[inquiry_cols].apply(pd.to_numeric, errors="coerce")
    out["BUREAU_INQUIRIES_12M"] = inq_df.sum(axis=1, min_count=1).astype("float64")

    ordered = [id_col] + app_feature_cols
    forbidden = (protected_cols | {target_col}) & set(ordered)
    if forbidden:
        raise ValueError(f"Governance violation: forbidden columns in app features: {forbidden}")
    return out[ordered]
