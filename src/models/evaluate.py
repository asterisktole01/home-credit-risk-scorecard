"""Credit risk evaluation metrics, reliability curve data, and §6 Champion selection."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)

from src.data.bronze import load_config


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


def compute_tier_pnl(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cutoff_1: float,
    cutoff_2: float,
    config_path: Path = Path("conf/config.yaml"),
) -> dict[str, float]:
    """Compute per-applicant expected P&L and tier mix for (cutoff_1, cutoff_2)."""
    biz = load_config(config_path)["business"]
    lgd = float(biz["lgd"])
    margin = float(biz["interest_margin"])
    ref_cost = float(biz["referral_cost"])

    y_t = np.asarray(y_true, dtype="float64")
    y_p = np.asarray(y_prob, dtype="float64")
    approve = y_p < cutoff_1
    refer = (y_p >= cutoff_1) & (y_p < cutoff_2)
    decline = y_p >= cutoff_2

    loan_pnl = np.where(y_t == 0, margin, -lgd)
    total_pnl = float(loan_pnl[approve].sum() + (loan_pnl[refer] - ref_cost).sum())
    n = float(len(y_t))
    return {
        "expected_pnl": round(total_pnl / n, 6),
        "approve_rate": round(float(approve.mean()), 4),
        "refer_rate": round(float(refer.mean()), 4),
        "decline_rate": round(float(decline.mean()), 4),
    }


def optimize_pnl_cutoffs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    config_path: Path = Path("conf/config.yaml"),
    grid_size: int = 40,
) -> dict[str, float]:
    """Grid-search (Cutoff_1, Cutoff_2) on Dev OOF to maximize P&L within referral capacity."""
    biz = load_config(config_path)["business"]
    cap = float(biz["referral_capacity"])
    y_t = np.asarray(y_true, dtype="float64")
    y_p = np.asarray(y_prob, dtype="float64")

    grid = np.quantile(y_p, np.linspace(0.05, 0.98, grid_size))
    best: dict[str, float] | None = None

    for i, c1 in enumerate(grid):
        for c2 in grid[i:]:
            res = compute_tier_pnl(y_t, y_p, float(c1), float(c2), config_path)
            if res["refer_rate"] > cap:
                continue
            if best is None or res["expected_pnl"] > best["expected_pnl"]:
                best = {"cutoff_1": round(float(c1), 5), "cutoff_2": round(float(c2), 5), **res}

    assert best is not None
    return best
