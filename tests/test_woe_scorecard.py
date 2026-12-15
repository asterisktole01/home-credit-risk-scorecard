"""Unit tests for MonotonicWoEBinner (src/models/woe.py) and Scorecard (src/models/scorecard.py)."""

import numpy as np
import pandas as pd
import pytest

from src.models.scorecard import build_scorecard_pipeline, extract_points_table, pd_to_score
from src.models.woe import MonotonicWoEBinner


def _make_scorecard_df(n: int = 500, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    signal = rng.normal(0.0, 1.0, n)
    collinear = signal * 2.0 + rng.normal(0.0, 0.05, n)
    noise = rng.normal(0.0, 1.0, n)
    thin = np.where(rng.random(n) < 0.25, np.nan, signal + rng.normal(0.0, 0.3, n))
    cat = rng.choice(["Higher education", "Secondary", "RareLevel"], n, p=[0.4, 0.596, 0.004])

    logit = -1.2 + 1.5 * signal
    y = pd.Series((rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype("int64"), name="TARGET")
    x = pd.DataFrame({
        "SIGNAL": signal,
        "COLLINEAR_SIGNAL": collinear,
        "WEAK_NOISE": noise,
        "THIN_FEATURE": thin,
        "NAME_EDUCATION_TYPE": cat,
    })
    return x, y


def test_woe_monotonic_and_missing_bin() -> None:
    """Verify monotonic bad-rate ordering across observed bins and explicit Missing bin."""
    x, y = _make_scorecard_df(n=600)
    binner = MonotonicWoEBinner(min_iv=0.0, max_corr=1.0).fit(x[["THIN_FEATURE"]], y)

    spec = binner.specs_["THIN_FEATURE"]
    assert "Missing / No history" in spec["labels"]
    obs_count = len(spec["edges"]) - 1
    obs_rates = spec["bin_bads"][:obs_count] / (
        spec["bin_goods"][:obs_count] + spec["bin_bads"][:obs_count]
    )
    diffs = np.diff(obs_rates)
    assert np.all(diffs >= -1e-12) or np.all(diffs <= 1e-12)


def test_woe_iv_and_collinearity_screening() -> None:
    """Verify weak (IV < 0.02) and redundant (|corr| >= 0.70) features are dropped."""
    x, y = _make_scorecard_df(n=600)
    binner = MonotonicWoEBinner(min_iv=0.02, max_corr=0.70).fit(x, y)

    assert "WEAK_NOISE" not in binner.selected_features_
    assert not (
        "SIGNAL" in binner.selected_features_
        and "COLLINEAR_SIGNAL" in binner.selected_features_
    )


def test_scorecard_pdo_scaling_and_points_table() -> None:
    """Verify 600-base / 50:1 odds / PDO=20 scaling and points table structure."""
    # At Good:Bad = 50:1 -> PD = 1/51 -> score == 600.0
    # Doubling odds to 100:1 -> PD = 1/101 -> score == 620.0
    scores = pd_to_score(np.array([1.0 / 51.0, 1.0 / 101.0]))
    assert scores[0] == pytest.approx(600.0, abs=0.2)
    assert scores[1] == pytest.approx(620.0, abs=0.2)

    x, y = _make_scorecard_df(n=500)
    pipe = build_scorecard_pipeline().fit(x, y)
    pts_df = extract_points_table(pipe)
    expected_cols = {"feature", "bin", "count", "bad_rate_pct", "woe", "iv", "points"}
    assert expected_cols.issubset(set(pts_df.columns))
    assert len(pts_df) > 0
