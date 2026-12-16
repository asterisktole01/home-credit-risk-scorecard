"""Pydantic contracts and uploaded-CSV input validation for FastAPI & Gradio serving."""

from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from src.data.bronze import load_config
from src.features.app_features import validate_application_columns


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: str
    feature_version: str
    model_loaded: bool


class ApplicantScoreResult(BaseModel):
    """Per-applicant scoring response schema for /score and /applicant/{id}."""

    SK_ID_CURR: int
    calibrated_pd: float
    credit_score: float
    risk_tier: str
    action: str
    history_status: str
    top_reasons: str


def validate_uploaded_application(
    df: pd.DataFrame,
    config_path: Path = Path("conf/config.yaml"),
) -> None:
    """Validate uploaded application CSV: no TARGET, unique SK_ID_CURR, required columns."""
    cfg = load_config(config_path)
    target_col = str(cfg["split"]["stratify_col"])
    if target_col in df.columns:
        raise ValueError(f"Uploaded CSV must not contain target column '{target_col}'")

    inquiry_cols = list(cfg["features"]["bureau_inquiry_cols"])
    validate_application_columns(df, inquiry_cols)
