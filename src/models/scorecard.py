"""WoE Logistic Regression scorecard pipeline, PDO scaling, and points table."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.bronze import load_config
from src.models.woe import MonotonicWoEBinner


def build_scorecard_pipeline(
    config_path: Path = Path("conf/config.yaml"),
    c_reg: float = 1.0,
) -> Pipeline:
    """Build an unfitted sklearn Pipeline: MonotonicWoEBinner -> LogisticRegression."""
    cfg = load_config(config_path)
    cat_cols = tuple(cfg["features"]["categorical"])
    binner = MonotonicWoEBinner(categorical_features=cat_cols)
    clf = LogisticRegression(C=c_reg, max_iter=1000)
    return Pipeline([("woe", binner), ("lr", clf)])


def pd_to_score(
    pd_prob: np.ndarray,
    config_path: Path = Path("conf/config.yaml"),
) -> np.ndarray:
    """Convert calibrated PD into credit scorecard points (higher score = lower risk)."""
    sc_cfg = load_config(config_path)["scorecard"]
    base_score = int(sc_cfg["base_score"])
    base_odds = float(sc_cfg["base_odds"])
    pdo = int(sc_cfg["pdo"])

    clipped = np.clip(np.asarray(pd_prob, dtype="float64"), 1e-6, 1.0 - 1e-6)
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    good_bad_odds = (1.0 - clipped) / clipped
    return np.round(offset + factor * np.log(good_bad_odds), 1)


def extract_points_table(
    pipeline: Pipeline,
    config_path: Path = Path("conf/config.yaml"),
) -> pd.DataFrame:
    """Extract human-readable Scorecard Points Table from a fitted scorecard Pipeline."""
    sc_cfg = load_config(config_path)["scorecard"]
    base_score = int(sc_cfg["base_score"])
    base_odds = float(sc_cfg["base_odds"])
    pdo = int(sc_cfg["pdo"])

    binner: MonotonicWoEBinner = pipeline.named_steps["woe"]
    clf: LogisticRegression = pipeline.named_steps["lr"]

    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    n_feats = len(binner.selected_features_)
    intercept = float(clf.intercept_[0])

    rows: list[dict[str, Any]] = []
    for feat, coef in zip(binner.selected_features_, clf.coef_[0], strict=True):
        spec = binner.specs_[feat]
        if spec["kind"] == "num":
            has_miss = len(spec["labels"]) > len(spec["woe"])
            woes = list(spec["woe"]) + ([spec["missing_woe"]] if has_miss else [])
        else:
            woes = [spec["cat_map"][lbl] for lbl in spec["labels"]]

        for lbl, w, g, b in zip(
            spec["labels"], woes, spec["bin_goods"], spec["bin_bads"], strict=True
        ):
            pts = (offset / n_feats) - factor * (intercept / n_feats + float(coef) * float(w))
            tot = float(g + b)
            rows.append(
                {
                    "feature": feat,
                    "bin": lbl,
                    "count": int(tot),
                    "bad_rate_pct": round((float(b) / tot * 100.0) if tot > 0 else 0.0, 2),
                    "woe": round(float(w), 4),
                    "iv": round(float(spec["iv"]), 4),
                    "points": round(float(pts), 1),
                }
            )
    return pd.DataFrame(rows)
