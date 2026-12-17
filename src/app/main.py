"""FastAPI scoring service (/health, /score, /applicant/{id}) with Gold history lookup."""

import io
import json
import pathlib
from pathlib import Path
from typing import Any

import gradio as gr
import mlflow
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src.app.ui import BANK_CSS, BANK_THEME, build_gradio_ui
from src.data.bronze import load_config
from src.features.app_features import build_app_features
from src.serving.schemas import (
    ApplicantScoreResult,
    HealthResponse,
    validate_uploaded_application,
)


def _load_model_portably(model_path: Path) -> Any:
    """Load a Windows-exported MLflow model on Linux by mapping WindowsPath to PosixPath."""
    windows_path = pathlib.WindowsPath
    try:
        pathlib.WindowsPath = pathlib.PosixPath
        return mlflow.pyfunc.load_model(str(model_path))
    finally:
        pathlib.WindowsPath = windows_path


def _load_serving_state(config_path: Path) -> dict[str, Any]:
    cfg = load_config(config_path)
    champ_dir = Path(cfg["paths"]["models_dir"]) / "champion"
    gold_dir = Path(cfg["paths"]["gold_dir"])
    meta = json.loads((champ_dir / "metadata.json").read_text(encoding="utf-8"))

    manifest_path = gold_dir / "MANIFEST.json"
    if manifest_path.exists():
        gold_ver = json.loads(manifest_path.read_text(encoding="utf-8")).get("feature_version")
        if gold_ver != meta["feature_version"]:
            raise RuntimeError(
                f"Version mismatch: Gold={gold_ver} vs Model={meta['feature_version']}"
            )

    history_cols = list(cfg["features"]["bureau"]) + list(cfg["features"]["internal"])
    all_features = list(cfg["features"]["application"]) + history_cols
    gold_pq = gold_dir / "model_features.parquet"
    history_df = (
        pd.read_parquet(gold_pq, columns=["SK_ID_CURR"] + history_cols).set_index("SK_ID_CURR")
        if gold_pq.exists()
        else pd.DataFrame(columns=["SK_ID_CURR"] + history_cols).set_index("SK_ID_CURR")
    )

    return {
        "config_path": config_path,
        "model": _load_model_portably(champ_dir),
        "feature_version": str(meta["feature_version"]),
        "cutoff_1": float(meta["cutoff_1"]),
        "cutoff_2": float(meta["cutoff_2"]),
        "history_cols": history_cols,
        "all_features": all_features,
        "history_df": history_df,
        "gold_pq": gold_pq,
    }


def score_dataframe(
    app_df: pd.DataFrame,
    state: dict[str, Any],
    cutoff_1: float | None = None,
    cutoff_2: float | None = None,
) -> pd.DataFrame:
    """Validate uploaded application DF, join Gold history, and score via pyfunc."""
    validate_uploaded_application(app_df, config_path=state["config_path"])
    app_feats = build_app_features(app_df, config_path=state["config_path"])

    joined = app_feats.merge(
        state["history_df"], on="SK_ID_CURR", how="left"
    )
    joined["HAS_BUREAU_HISTORY"] = joined["HAS_BUREAU_HISTORY"].fillna(0).astype("int64")
    joined["HAS_INTERNAL_HISTORY"] = joined["HAS_INTERNAL_HISTORY"].fillna(0).astype("int64")

    c1 = state["cutoff_1"] if cutoff_1 is None else float(cutoff_1)
    c2 = max(c1, state["cutoff_2"] if cutoff_2 is None else float(cutoff_2))
    preds = state["model"].predict(joined[state["all_features"]])
    pd_vals = preds["calibrated_pd"].to_numpy(dtype="float64")
    preds["risk_tier"] = [
        "Low" if p < c1 else ("Medium" if p < c2 else "High") for p in pd_vals
    ]
    preds["action"] = [
        "Auto-approve" if p < c1 else ("Refer" if p < c2 else "Decline") for p in pd_vals
    ]
    preds.insert(0, "SK_ID_CURR", joined["SK_ID_CURR"].to_numpy())
    return preds


def create_app(config_path: Path = Path("conf/config.yaml")) -> FastAPI:
    """Create FastAPI app with /health, /score, and /applicant/{sk_id_curr}."""
    state = _load_serving_state(config_path)
    app = FastAPI(title="Home Credit Risk Scorecard API", version=state["feature_version"])
    app.state.serving = state

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            feature_version=state["feature_version"],
            model_loaded=state["model"] is not None,
        )

    @app.post("/score", response_model=list[ApplicantScoreResult])
    async def score_csv(
        file: UploadFile = File(...),
        cutoff_1: float | None = Query(default=None, ge=0.0, le=1.0),
        cutoff_2: float | None = Query(default=None, ge=0.0, le=1.0),
    ) -> list[dict[str, Any]]:
        raw_bytes = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
            scored = score_dataframe(df, state, cutoff_1=cutoff_1, cutoff_2=cutoff_2)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return scored.to_dict(orient="records")

    @app.get("/applicant/{sk_id_curr}", response_model=ApplicantScoreResult)
    def score_applicant(
        sk_id_curr: int,
        cutoff_1: float | None = Query(default=None, ge=0.0, le=1.0),
        cutoff_2: float | None = Query(default=None, ge=0.0, le=1.0),
    ) -> dict[str, Any]:
        gold_pq: Path = state["gold_pq"]
        if not gold_pq.exists():
            raise HTTPException(status_code=404, detail="Gold snapshot not mounted")
        row_df = pd.read_parquet(gold_pq, filters=[("SK_ID_CURR", "==", sk_id_curr)])
        if row_df.empty:
            raise HTTPException(status_code=404, detail=f"Applicant {sk_id_curr} not found")
        params = {
            "cutoff_1": state["cutoff_1"] if cutoff_1 is None else cutoff_1,
            "cutoff_2": state["cutoff_2"] if cutoff_2 is None else cutoff_2,
        }
        preds = state["model"].predict(row_df[state["all_features"]], params=params)
        preds.insert(0, "SK_ID_CURR", row_df["SK_ID_CURR"].to_numpy())
        return preds.iloc[0].to_dict()

    gr.mount_gradio_app(
        app,
        build_gradio_ui(state, score_dataframe),
        path="/ui",
        theme=BANK_THEME,
        css=BANK_CSS,
    )
    return app


app = create_app() if Path("models/champion/metadata.json").exists() else FastAPI()
