# Model Card: Home Credit Mass Retail PD & Scorecard System

## 1. Model Overview
- **Model Name:** Home Credit WoE Logistic Regression Scorecard (`WoE_Scorecard`)
- **Feature Version:** `v1` (38 candidate features across Application, External Bureau, and Internal History; in-fold screened to `IV >= 0.02`, `|ρ| < 0.70`, max 30 features)
- **Scorecard Scaling:** Base score `600` at `50:1` Good:Bad odds, `PDO = 20`
- **Serving Artifact:** `models/champion/` (`HomeCreditPyfunc` MLflow pyfunc)

## 2. Intended Use & Decisions
- **Primary Use:** Estimate calibrated Probability of Default (PD) for mass retail loan applicants and route to three underwriting actions:
  - **Low (`PD < Cutoff_1`):** Auto-approve
  - **Medium (`Cutoff_1 <= PD < Cutoff_2`):** Refer to manual underwriting
  - **High (`PD >= Cutoff_2`):** Decline
- **Business Parameters (`conf/config.yaml`):** `LGD = 0.45`, `interest_margin = 0.08`, `referral_cost = 0.01`, `referral_capacity = 0.15`
- **Dev OOF Optimal Cutoffs:** `Cutoff_1 = 0.1544`, `Cutoff_2 = 0.1544` (`expected_pnl = +0.043379` per applicant)

## 3. Data & Anti-Leakage Governance
- **Split:** Stratified `80/20` Dev / Holdout split (`seed = 42`) created **before** any EDA or feature engineering (`data/silver/split_manifest.parquet`).
- **In-Fold Fitting:** All WoE binning (`MonotonicWoEBinner`), rare-category grouping, IV/collinearity screening, and logistic regression fitting run strictly inside each CV training fold.
- **Thin-File Handling:** Missing bureau and internal history aggregates are never zero-filled; they route to explicit `"Missing / No history"` WoE bins alongside `HAS_BUREAU_HISTORY` and `HAS_INTERNAL_HISTORY`.

## 4. Performance Summary

| Metric | Dev 5-Fold OOF (`WoE_Scorecard`) | Dev 5-Fold OOF (`Calibrated_LightGBM`) | Locked Holdout 20% (`WoE_Scorecard`) |
|---|---|---|---|
| `PR_AUC` | `0.22584` | `0.25813` | `0.23130` |
| `ROC_AUC` | `0.75038` | `0.77043` | `0.75185` |
| `Gini` | `0.50076` | `0.54087` | `0.50370` |
| `KS` | `0.37765` | `0.40437` | `0.37507` |
| `Brier` | `0.06852` | `0.06705` | `0.06831` |
| `Mean_Predicted_PD` | `0.08071` | `0.08081` | `0.08018` |
| `Actual_Default_Rate` | `0.08073` | `0.08073` | `0.08073` |

- **Holdout P&L (`cutoff_1 = cutoff_2 = 0.1544`):** `expected_pnl = +0.04357` per applicant (`86.27%` Auto-approve, `13.73%` Decline).
- **Champion Rationale:** `WoE_Scorecard` was selected by human sign-off for banking interpretability, monotonic bin points, and auditable adverse-action reason codes.

## 5. Fairness & Disparate Impact (`AIR >= 0.80`)
- **Excluded Protected Attributes:** `CODE_GENDER`, `NAME_FAMILY_STATUS`, and `CNT_CHILDREN` are never included in `gold.model_features` and are monitored post-hoc in `gold.fairness_audit_slice`.
- **Dev Audit (`cutoff = 0.1544`):**
  - `CODE_GENDER`: `F = 1.0000`, `M = 0.9421` (Passes `>= 0.80`)
  - `NAME_FAMILY_STATUS`: `Civil marriage = 0.8863`, `Married = 0.9488`, `Separated = 0.9529`, `Single / not married = 0.8800`, `Widow = 1.0000` (All pass `>= 0.80`)
  - `CNT_CHILDREN_BAND`: `0 = 1.0000`, `1 = 0.9657`, `2 = 0.9552`, `3+ = 0.9262` (All pass `>= 0.80`)
  - `AGE_BAND` (monitored, kept as banded WoE): `<=25 = 0.6187` (`60.09%` approval vs `97.11%` for `65+`). Younger applicants exhibit higher observed default rates; documented here for compliance review.

## 6. Limitations
- **No Out-of-Time (OOT) Validation:** The Home Credit dataset has no application timestamp, so validation is out-of-sample only.
- **Population Drift:** `application_test` shows `CSI = 1.6311` (`Action`) on `CREDIT_TERM` and `0.1138` (`Watch`) on `CREDIT_INCOME_RATIO`; ongoing PSI/CSI monitoring is required in production.
