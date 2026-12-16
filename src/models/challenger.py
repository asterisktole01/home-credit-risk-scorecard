"""LightGBM challenger model with frozen-category alignment and FrozenEstimator calibration."""

from pathlib import Path
from typing import Any, Self

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.bronze import load_config


class CategoricalAligner(BaseEstimator, TransformerMixin):
    """Freeze training category levels per fold for LightGBM native categoricals."""

    def __init__(self, cat_cols: tuple[str, ...]) -> None:
        self.cat_cols = cat_cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        """Record sorted unique non-null category levels from training data."""
        self.categories_: dict[str, list[str]] = {}
        for col in self.cat_cols:
            if col in X.columns:
                self.categories_[col] = sorted(X[col].dropna().astype(str).unique().tolist())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Cast categorical columns to pd.Categorical with frozen training levels."""
        out = X.copy()
        for col, cats in self.categories_.items():
            s = out[col].where(out[col].notna(), np.nan)
            out[col] = pd.Categorical(s.astype("object"), categories=cats)
        return out


def fit_calibrated_lgbm(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    config_path: Path = Path("conf/config.yaml"),
    method: str = "sigmoid",
    seed_offset: int = 0,
) -> CalibratedClassifierCV:
    """Fit LightGBM on 80% inner fold and calibrate on held-out 20% via FrozenEstimator."""
    cfg = load_config(config_path)
    seed = int(cfg["split"]["seed"]) + seed_offset
    cat_cols = tuple(cfg["features"]["categorical"])

    x_fit, x_cal, y_fit, y_cal = train_test_split(
        X_tr, y_tr.to_numpy(), test_size=0.20, random_state=seed, stratify=y_tr.to_numpy()
    )
    aligner = CategoricalAligner(cat_cols)
    x_fit_al = aligner.fit_transform(x_fit)
    x_cal_al = aligner.transform(x_cal)

    lgbm = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=100,
        subsample_for_bin=100_000,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        x_fit_al,
        y_fit,
        eval_X=x_cal_al,
        eval_y=y_cal,
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    fitted_pipe = Pipeline([("align", aligner), ("lgbm", lgbm)])
    calibrator = CalibratedClassifierCV(estimator=FrozenEstimator(fitted_pipe), method=method)
    calibrator.fit(x_cal, y_cal)
    return calibrator
