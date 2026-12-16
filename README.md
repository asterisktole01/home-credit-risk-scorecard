# Home Credit Mass Retail PD & Scorecard System

An end-to-end, leakage-free **Probability of Default (PD)** & **Banking Credit Scorecard** system built on the Home Credit Default Risk dataset, structured around **CRISP-DM** and deployed via **FastAPI + Gradio** in **Docker**.

---

## 1. Business Understanding
Estimate a **calibrated Probability of Default (PD)** for mass retail loan applicants, convert it into an interpretable banking points scorecard (`600` pts at `50:1` Good:Bad odds, `PDO = 20`), and route applications into three operational underwriting actions:

| Risk Tier | Rule | Action |
|---|---|---|
| **Low** | `PD < Cutoff_1` | Auto-approve |
| **Medium** | `Cutoff_1 <= PD < Cutoff_2` | Refer to manual underwriting |
| **High** | `PD >= Cutoff_2` | Decline |

- **Business Parameters (`conf/config.yaml`):** `LGD = 0.45`, `interest_margin = 0.08`, `referral_cost = 0.01`, `referral_capacity = 0.15`.
- **Champion Governance Rule:** Retain the interpretable **WoE Logistic Scorecard** unless a calibrated LightGBM challenger improves Dev OOF `PR-AUC` by `>= +0.01` with no worse Brier score, and passes human sign-off.

---

## 2. Data Understanding
- **8 Relational Tables (`data/raw/`):** `application_train` (307,511 rows), `application_test` (48,744 rows), `bureau`, `bureau_balance`, `previous_application`, `installments_payments`, `POS_CASH_balance`, and `credit_card_balance`.
- **Key Findings (`notebooks/my_eda.ipynb`, Dev 80% split only):**
  - **Target Prevalence:** `8.07%` default rate.
  - **Thin-File Signal:** Missingness in `HAS_BUREAU_HISTORY` and `HAS_INTERNAL_HISTORY` carries statistically significant risk differences—zero-filling would conflate `"no history"` with `"0"` and bias the scorecard.
  - **Domain Anomalies:** `DAYS_EMPLOYED == 365243` (~18% of applicants) represents pensioners/unemployed and is isolated via `FLAG_DAYS_EMPLOYED_ANOM`.

---

## 3. Data Preparation (Bronze → Split → Silver → Gold)
1. **Bronze (`src/data/bronze.py`):** DuckDB CSV → Parquet ingest with explicit schemas and row-count reconciliation.
2. **Immutable Split (`src/data/silver.py`):** Stratified `80/20` Dev/Holdout split (`seed = 42`) created **first** (`data/silver/split_manifest.parquet`), verified for disjointness and `< 0.2 pp` default-rate gap.
3. **Silver (`src/data/silver.py`):** Stateless deterministic cleaning (`365243 -> NULL`, `XNA -> NULL`, `DAYS_CREDIT <= 0`, orphan `bureau_balance` exclusion, R4 installment roll-up).
4. **Gold (`src/features/build_gold.py`):** 1 flat row per `SK_ID_CURR` with **38 candidate features** (16 pure-pandas Group A application features + 8 Group B Bureau SQL aggregates + 14 Group C Internal SQL aggregates), zero `TARGET`, and zero protected attributes (`CODE_GENDER`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN` isolated in `fairness_audit_slice.parquet`).

---

## 4. Modeling
- **Baseline / Champion (`src/models/woe.py`, `src/models/scorecard.py`):** In-fold `MonotonicWoEBinner` (quantile + monotonic bad-rate merging, explicit `"Missing / No history"` bin, `IV >= 0.02`, `|ρ| < 0.70` screen) → `LogisticRegression` → PDO points scaling & plain-English adverse-action reason codes (`src/models/explain.py`).
- **Challenger (`src/models/challenger.py`):** `LGBMClassifier` with `CategoricalAligner` + inner-fold `FrozenEstimator` probability calibration.

---

## 5. Evaluation (Dev 5-Fold OOF & Locked Holdout)

| Metric | Dev 5-Fold OOF (`WoE_Scorecard`) | Dev 5-Fold OOF (`Calibrated_LightGBM`) | Locked Holdout 20% (`WoE_Scorecard`) |
|---|---|---|---|
| `PR_AUC` | `0.22584` | `0.25813` | `0.23130` |
| `ROC_AUC` | `0.75038` | `0.77043` | `0.75185` |
| `Gini` | `0.50076` | `0.54087` | `0.50370` |
| `KS` | `0.37765` | `0.40437` | `0.37507` |
| `Brier` | `0.06852` | `0.06705` | `0.06831` |
| `Mean_Predicted_PD` | `0.08071` | `0.08081` | `0.08018` |
| `Actual_Default_Rate` | `0.08073` | `0.08073` | `0.08073` |

- **Holdout P&L (`Cutoff_1 = Cutoff_2 = 0.1544`):** `expected_pnl = +0.04357` per applicant (`86.27%` Auto-approve, `13.73%` Decline).
- **Fairness (`AIR >= 0.80`):** All excluded protected attributes pass (`CODE_GENDER >= 0.94`, `NAME_FAMILY_STATUS >= 0.88`, `CNT_CHILDREN_BAND >= 0.93`). See [docs/model_card.md](docs/model_card.md) for full details and limitations.

---

## 6. Deployment (FastAPI + Gradio + Docker)

### Batch Application Scoring (`/ui`)
![Batch Application Scoring](visuals/credit_risk_web_tab1.png)

### Single Applicant Drill-Down (`/ui`)
![Applicant Drill-Down](visuals/credit_risk_web_tab2.png)

### Quickstart
```powershell
# 1. Run tests & linter
uv run ruff check src/ tests/
uv run pytest

# 2. Run local FastAPI + Gradio server
uv run uvicorn src.app.main:app --port 8000
# Open http://127.0.0.1:8000/ui

# 3. Or run via Docker (with mounted Gold snapshot)
docker build -t home-credit-scorecard .
docker run -p 8000:8000 -v "${PWD}/data/gold:/app/data/gold:ro" home-credit-scorecard
```
