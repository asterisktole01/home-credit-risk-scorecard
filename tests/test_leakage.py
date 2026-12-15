"""Anti-leakage tests: in-fold fit invariance (L7) and label-shuffle sanity check (L8)."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.scorecard import build_scorecard_pipeline


def _synthetic_credit_df(n: int = 600, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = np.where(rng.random(n) < 0.25, np.nan, rng.uniform(0.0, 1.0, n))
    cat1 = rng.choice(["Higher education", "Secondary"], n, p=[0.4, 0.6])
    cat2 = rng.choice(["Working", "Pensioner"], n, p=[0.7, 0.3])

    logit = -1.5 + 1.2 * x1 - 0.8 * np.nan_to_num(x2, nan=0.5)
    probs = 1.0 / (1.0 + np.exp(-logit))
    y = pd.Series((rng.random(n) < probs).astype("int64"), name="TARGET")
    x = pd.DataFrame({
        "EXT_SOURCE_2": x1,
        "BUREAU_DEBT_CREDIT_RATIO": x2,
        "NAME_EDUCATION_TYPE": cat1,
        "NAME_INCOME_TYPE": cat2,
    })
    return x, y


def test_in_fold_fit_invariance() -> None:
    """Verify L7: mutating validation-fold data leaves fitted pipeline state unchanged."""
    x, y = _synthetic_credit_df(n=500, seed=42)
    x_tr, y_tr = x.iloc[:400].copy(), y.iloc[:400].copy()
    x_val_a = x.iloc[400:].copy()
    x_val_b = x_val_a.copy()
    x_val_b["EXT_SOURCE_2"] = 999.0

    pipe_a = build_scorecard_pipeline().fit(x_tr, y_tr)
    _ = pipe_a.predict_proba(x_val_a)

    pipe_b = build_scorecard_pipeline().fit(x_tr, y_tr)
    _ = pipe_b.predict_proba(x_val_b)

    feats_a = pipe_a.named_steps["woe"].selected_features_
    feats_b = pipe_b.named_steps["woe"].selected_features_
    assert feats_a == feats_b
    pd.testing.assert_frame_equal(
        pipe_a.named_steps["woe"].iv_table_, pipe_b.named_steps["woe"].iv_table_
    )
    np.testing.assert_allclose(pipe_a.named_steps["lr"].coef_, pipe_b.named_steps["lr"].coef_)


def test_label_shuffle_sanity_auc() -> None:
    """Verify L8: 5-fold CV ROC-AUC on randomly shuffled labels is ~0.50."""
    x, y = _synthetic_credit_df(n=600, seed=7)
    rng = np.random.default_rng(123)
    y_shuffled = pd.Series(rng.permutation(y.to_numpy()), index=y.index)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(x), dtype="float64")
    for tr_idx, val_idx in skf.split(x, y_shuffled):
        pipe = build_scorecard_pipeline().fit(x.iloc[tr_idx], y_shuffled.iloc[tr_idx])
        oof[val_idx] = pipe.predict_proba(x.iloc[val_idx])[:, 1]

    auc = roc_auc_score(y_shuffled, oof)
    assert 0.45 <= auc <= 0.55
