"""Per-applicant adverse-action reason codes from WoE Scorecard points-below-max."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.bronze import load_config
from src.models.woe import MonotonicWoEBinner

REASON_MESSAGES: dict[str, str] = {
    "EXT_SOURCE_1": "Low external credit bureau score from reporting agency 1",
    "EXT_SOURCE_2": "Low external credit bureau score from reporting agency 2",
    "EXT_SOURCE_3": "Low external credit bureau score from reporting agency 3",
    "EXT_SOURCE_MEAN": "Low average external credit bureau score across reporting agencies",
    "EXT_SOURCE_MIN": "Weakest external credit bureau score across reporting agencies is low",
    "CREDIT_INCOME_RATIO": "High requested loan amount relative to annual income",
    "ANNUITY_INCOME_RATIO": "High monthly loan installment relative to annual income",
    "GOODS_CREDIT_RATIO": "Low goods-to-credit ratio (high financing share)",
    "CREDIT_TERM": "Long loan repayment term",
    "EMPLOYED_AGE_RATIO": "Short employment tenure relative to applicant age",
    "FLAG_DAYS_EMPLOYED_ANOM": "Non-standard or unverified employment duration",
    "AGE_YEARS": "Applicant age risk band",
    "NAME_EDUCATION_TYPE": "Education level risk band",
    "NAME_INCOME_TYPE": "Income source risk band",
    "REGION_RATING_CLIENT_W_CITY": "Higher-risk regional and city rating",
    "BUREAU_INQUIRIES_12M": "Frequent external credit bureau inquiries over the past 12 months",
    "BUREAU_LOAN_COUNT": "Elevated number of external credit bureau loans",
    "BUREAU_ACTIVE_COUNT": "High number of currently active external loans",
    "BUREAU_CLOSED_COUNT": "Limited closed external credit history",
    "BUREAU_DEBT_CREDIT_RATIO": "High external debt-to-credit utilization ratio",
    "BUREAU_MAX_OVERDUE_DAYS": "Past-due payment history on external credit bureau accounts",
    "BUREAU_DAYS_SINCE_LAST_CREDIT": "Very recent external credit account opening",
    "BB_WORST_STATUS_12M": (
        "Recent delinquency in external bureau monthly balance over the past 12 months"
    ),
    "HAS_BUREAU_HISTORY": "No prior external credit bureau history on file",
    "PREV_APP_COUNT": "Limited or high volume of previous internal loan applications",
    "PREV_APPROVAL_RATE": "Low historical internal loan approval rate",
    "PREV_REFUSAL_RATE": "Prior internal loan application refusals",
    "PREV_DAYS_SINCE_LAST_DECISION": "Very recent prior internal loan application decision",
    "PREV_CREDIT_TO_APPLICATION_MEAN": "High approved-to-requested ratio on prior internal loans",
    "INST_PAYMENT_DIFF_VAR_12M": "Irregular installment payment amounts over the past 12 months",
    "INST_LATE_RATE_12M": "Frequent late installment payments over the past 12 months",
    "INST_MAX_DPD_12M": "Days past due on recent installments over the past 12 months",
    "INST_UNDERPAYMENT_RATE_12M": (
        "Frequent partial or underpaid installments over the past 12 months"
    ),
    "POS_MAX_DPD": "Past-due payment history on point-of-sale or cash loans",
    "CC_UTILIZATION_MEAN_12M": "High average credit card utilization over the past 12 months",
    "CC_UTILIZATION_MAX_12M": "High peak credit card utilization over the past 12 months",
    "CC_MAX_DPD": "Past-due payment history on credit card accounts",
    "HAS_INTERNAL_HISTORY": "No prior internal credit history on file",
}


def scorecard_points_below_max(
    pipeline: Pipeline,
    X: pd.DataFrame,
    config_path: Path = Path("conf/config.yaml"),
) -> pd.DataFrame:
    """Compute per-feature points lost relative to each feature's best bin."""
    pdo = int(load_config(config_path)["scorecard"]["pdo"])
    factor = pdo / np.log(2.0)

    binner: MonotonicWoEBinner = pipeline.named_steps["woe"]
    clf: LogisticRegression = pipeline.named_steps["lr"]
    x_woe = binner.transform(X)

    lost_pts: dict[str, np.ndarray] = {}
    for feat, coef in zip(binner.selected_features_, clf.coef_[0], strict=True):
        spec = binner.specs_[feat]
        if spec["kind"] == "num":
            all_woes = list(spec["woe"]) + (
                [spec["missing_woe"]] if len(spec["labels"]) > len(spec["woe"]) else []
            )
        else:
            all_woes = list(spec["cat_map"].values())

        # Score contribution = -factor * coef * woe; max contribution is best bin
        contrib_all = -factor * float(coef) * np.asarray(all_woes, dtype="float64")
        max_contrib = float(np.max(contrib_all))
        row_contrib = -factor * float(coef) * x_woe[feat].to_numpy(dtype="float64")
        lost_pts[feat] = np.maximum(max_contrib - row_contrib, 0.0)

    return pd.DataFrame(lost_pts, index=X.index)


def explain_scorecard_reasons(
    pipeline: Pipeline,
    X: pd.DataFrame,
    config_path: Path = Path("conf/config.yaml"),
    top_k: int = 4,
) -> list[list[str]]:
    """Return top-k plain-English adverse-action reason codes per applicant."""
    lost_df = scorecard_points_below_max(pipeline, X, config_path=config_path)
    cols = lost_df.columns.to_numpy()
    vals = lost_df.to_numpy()

    reasons: list[list[str]] = []
    for row in vals:
        top_idx = np.argsort(-row)[:top_k]
        row_reasons = [
            f"{REASON_MESSAGES.get(cols[i], cols[i])} (-{row[i]:.1f} pts)"
            for i in top_idx
            if row[i] > 0.0
        ]
        reasons.append(row_reasons)
    return reasons
