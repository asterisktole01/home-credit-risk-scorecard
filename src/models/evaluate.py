"""Credit risk evaluation metrics, reliability curve data, and §6 Champion selection."""

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)


def compute_credit_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute banking discrimination and calibration metrics on OOF or holdout PDs."""
    y_t = np.asarray(y_true, dtype="int64")
    y_p = np.asarray(y_prob, dtype="float64")
    roc = float(roc_auc_score(y_t, y_p))
    pr = float(average_precision_score(y_t, y_p))
    fpr, tpr, _ = roc_curve(y_t, y_p)
    ks = float(np.max(tpr - fpr))
    brier = float(brier_score_loss(y_t, y_p))
    return {
        "PR_AUC": round(pr, 5),
        "ROC_AUC": round(roc, 5),
        "Gini": round(2.0 * roc - 1.0, 5),
        "KS": round(ks, 5),
        "Brier": round(brier, 5),
        "Mean_Predicted_PD": round(float(np.mean(y_p)), 5),
        "Actual_Default_Rate": round(float(np.mean(y_t)), 5),
    }


def compute_reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute quantile-binned reliability curve data for calibration inspection."""
    prob_true, prob_pred = calibration_curve(
        np.asarray(y_true, dtype="int64"),
        np.asarray(y_prob, dtype="float64"),
        n_bins=n_bins,
        strategy="quantile",
    )
    return pd.DataFrame({
        "bin_idx": np.arange(1, len(prob_pred) + 1),
        "mean_predicted_pd": np.round(prob_pred, 6),
        "observed_default_rate": np.round(prob_true, 6),
    })


def select_champion(metrics_df: pd.DataFrame) -> tuple[str, str]:
    """Apply pre-committed §6 Champion rule on Dev OOF metrics.

    Prefers WoE_Scorecard unless Calibrated_LightGBM improves Dev OOF PR-AUC
    by >= 0.01 AND achieves equal or lower Brier score.
    """
    woe_m = metrics_df.loc["WoE_Scorecard"]
    lgb_m = metrics_df.loc["Calibrated_LightGBM"]
    pr_gain = float(lgb_m["PR_AUC"] - woe_m["PR_AUC"])
    brier_diff = float(lgb_m["Brier"] - woe_m["Brier"])

    if pr_gain >= 0.01 and brier_diff <= 0.0:
        return (
            "Calibrated_LightGBM",
            f"Calibrated_LightGBM beats WoE_Scorecard on Dev OOF PR-AUC by "
            f"+{pr_gain:.4f} (>= +0.0100) AND lowers/matches Brier "
            f"({lgb_m['Brier']:.5f} vs {woe_m['Brier']:.5f}).",
        )
    return (
        "WoE_Scorecard",
        f"WoE_Scorecard retained per §6 governance rule: LightGBM PR-AUC gain is "
        f"{pr_gain:+.4f} (threshold +0.0100) and Brier delta is {brier_diff:+.5f}.",
    )
