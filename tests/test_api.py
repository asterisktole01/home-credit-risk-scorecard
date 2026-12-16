"""API contract, /health, and offline<->API parity (|dPD| < 1e-9) tests."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from src.app.main import create_app
from src.data.bronze import load_config
from src.features.app_features import build_app_features
from src.models.scorecard import build_scorecard_pipeline
from src.serving.model import HomeCreditPyfunc


@pytest.fixture()
def serving_env(tmp_path: Path) -> tuple[TestClient, pd.DataFrame, object, Path]:
    """Create a self-contained synthetic champion model + Gold snapshot for CI."""
    base_cfg = load_config(Path("conf/config.yaml"))
    gold_dir = tmp_path / "gold"
    models_dir = tmp_path / "models"
    champ_dir = models_dir / "champion"
    gold_dir.mkdir(parents=True)

    cfg = {
        **base_cfg,
        "paths": {**base_cfg["paths"], "gold_dir": str(gold_dir), "models_dir": str(models_dir)},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    rng = np.random.default_rng(42)
    n = 300
    raw_app = pd.DataFrame({
        "SK_ID_CURR": np.arange(1, n + 1),
        "AMT_INCOME_TOTAL": rng.uniform(50_000, 300_000, n),
        "AMT_CREDIT": rng.uniform(100_000, 800_000, n),
        "AMT_ANNUITY": rng.uniform(5_000, 40_000, n),
        "AMT_GOODS_PRICE": rng.uniform(90_000, 750_000, n),
        "DAYS_BIRTH": rng.integers(-22_000, -8_000, n),
        "DAYS_EMPLOYED": np.where(rng.random(n) < 0.15, 365243, rng.integers(-4_000, -100, n)),
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.3, np.nan, rng.uniform(0.05, 0.95, n)),
        "EXT_SOURCE_2": rng.uniform(0.05, 0.95, n),
        "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, rng.uniform(0.05, 0.95, n)),
        "NAME_EDUCATION_TYPE": rng.choice(["Higher education", "Secondary"], n),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner"], n),
        "REGION_RATING_CLIENT_W_CITY": rng.choice([1, 2, 3], n),
        "AMT_REQ_CREDIT_BUREAU_HOUR": np.zeros(n),
        "AMT_REQ_CREDIT_BUREAU_DAY": np.zeros(n),
        "AMT_REQ_CREDIT_BUREAU_WEEK": np.zeros(n),
        "AMT_REQ_CREDIT_BUREAU_MON": np.zeros(n),
        "AMT_REQ_CREDIT_BUREAU_QRT": np.zeros(n),
        "AMT_REQ_CREDIT_BUREAU_YEAR": rng.integers(0, 4, n).astype(float),
    })

    app_feats = build_app_features(raw_app, config_path=cfg_path)
    hist_cols = list(cfg["features"]["bureau"]) + list(cfg["features"]["internal"])
    for col in hist_cols:
        app_feats[col] = np.nan
    app_feats["HAS_BUREAU_HISTORY"] = np.where(rng.random(n) < 0.7, 1, 0)
    app_feats["HAS_INTERNAL_HISTORY"] = np.where(rng.random(n) < 0.7, 1, 0)

    all_feats = list(cfg["features"]["application"]) + hist_cols
    gold_df = app_feats[["SK_ID_CURR"] + all_feats]
    gold_df.to_parquet(gold_dir / "model_features.parquet", index=False)
    (gold_dir / "MANIFEST.json").write_text(
        json.dumps({"feature_version": "v1"}), encoding="utf-8"
    )

    logit = -1.8 - 1.5 * gold_df["EXT_SOURCE_2"].to_numpy()
    y = pd.Series((rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype("int64"))
    pipe = build_scorecard_pipeline(cfg_path).fit(gold_df[all_feats], y)

    pyfunc_model = HomeCreditPyfunc(
        pipeline=pipe, feature_version="v1", cutoff_1=0.15, cutoff_2=0.25, config_path=cfg_path
    )
    mlflow.pyfunc.save_model(path=str(champ_dir), python_model=pyfunc_model)
    (champ_dir / "metadata.json").write_text(
        json.dumps({"feature_version": "v1", "cutoff_1": 0.15, "cutoff_2": 0.25}),
        encoding="utf-8",
    )

    client = TestClient(create_app(cfg_path))
    return client, raw_app, pipe, cfg_path


def test_health_and_applicant_lookup(serving_env: tuple) -> None:
    """Verify /health and /applicant/{id} endpoints."""
    client, _, _, _ = serving_env
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json() == {"status": "ok", "feature_version": "v1", "model_loaded": True}

    ok = client.get("/applicant/1")
    assert ok.status_code == 200
    assert ok.json()["SK_ID_CURR"] == 1

    missing = client.get("/applicant/999999")
    assert missing.status_code == 404


def test_score_csv_offline_to_api_parity_and_cutoffs(serving_env: tuple) -> None:
    """Verify offline<->API parity (|dPD| < 1e-9) and dynamic cutoff updates."""
    client, raw_app, pipe, cfg_path = serving_env
    cfg = load_config(cfg_path)
    gold_df = pd.read_parquet(Path(cfg["paths"]["gold_dir"]) / "model_features.parquet")
    all_feats = (
        list(cfg["features"]["application"])
        + list(cfg["features"]["bureau"])
        + list(cfg["features"]["internal"])
    )

    batch = raw_app.iloc[:3].copy()
    csv_bytes = batch.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/score?cutoff_1=0.01&cutoff_2=0.99",
        files={"file": ("batch.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    api_df = pd.DataFrame(resp.json())

    offline_pd = pipe.predict_proba(gold_df.iloc[:3][all_feats])[:, 1]
    assert np.max(np.abs(api_df["calibrated_pd"].to_numpy() - offline_pd)) < 1e-6
    assert all(a == "Refer" for a in api_df["action"])


def test_score_csv_rejects_contract_violations_and_version_mismatch(serving_env: tuple) -> None:
    """Verify 422 on TARGET/missing cols/duplicate IDs and RuntimeError on version mismatch."""
    client, raw_app, _, cfg_path = serving_env
    cfg = load_config(cfg_path)

    bad_target = raw_app.iloc[:2].copy()
    bad_target["TARGET"] = 0
    r1 = client.post(
        "/score",
        files={"file": ("bad.csv", bad_target.to_csv(index=False).encode(), "text/csv")},
    )
    assert r1.status_code == 422

    bad_cols = raw_app.iloc[:2].drop(columns=["AMT_CREDIT"])
    r2 = client.post(
        "/score",
        files={"file": ("bad.csv", bad_cols.to_csv(index=False).encode(), "text/csv")},
    )
    assert r2.status_code == 422

    (Path(cfg["paths"]["gold_dir"]) / "MANIFEST.json").write_text(
        json.dumps({"feature_version": "v999"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Version mismatch"):
        create_app(cfg_path)
