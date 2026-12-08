# Architecture: Home Credit Mass Retail PD & Scorecard System

---

## 1. Goal

Estimate a **calibrated Probability of Default (PD)** for mass retail loan applicants, then turn it into a points-based scorecard and three operational actions:

| Tier | Rule | Action |
|---|---|---|
| Low | `PD < Cutoff_1` | Auto-approve |
| Medium | `Cutoff_1 ≤ PD < Cutoff_2` | Refer to manual underwriting |
| High | `PD ≥ Cutoff_2` | Decline / watch |

**Success metrics**

| Area | Metrics |
|---|---|
| Discrimination | PR-AUC (primary), ROC-AUC, Gini, KS |
| Calibration | Brier score and the reliability curve |
| Business | Expected P&L from the cutoffs (default loss vs lost margin) |

**Principles:** banking standard over Kaggle tricks. Interpretable, stable, leakage-free, with 25–40 features.

---

## 2. Decision Record (locked)

| ID | Decision |
|---|---|
| R1 | **PSI** = stability of the score/PD distribution; **CSI** = stability of each input feature |
| R2 | No application date exists → **out-of-sample validation only**. The out-of-time limitation is documented in the model card |
| R3 | `AMT_REQ_CREDIT_BUREAU_*` and `EXT_SOURCE_*` are tagged **External**, even though they sit in the application table |
| R4 | `installments_payments` is rolled up to **one row per installment** before applicant-level aggregation |
| R5 | No class reweighting by default. Weighting is only a tuning option. Always calibrate |
| R6 | Calibration uses `FrozenEstimator` on a separate calibration slice (no deprecated `cv="prefit"`) |
| R7 | The app displays the calibrated PD. Reason codes come from the raw log-odds (SHAP for LGBM, points for the scorecard) |
| R8 | `application_test` comes from the same period → expect low drift. An optional, clearly labelled synthetic stress scenario demonstrates alerting |
| R9 / Q3 | **Fair-lending, option A:** `CODE_GENDER`, `NAME_FAMILY_STATUS` and `CNT_CHILDREN` are **excluded from the model** but used for disparate-impact monitoring. **Age is kept**, as a banded WoE characteristic with documented justification |
| Q1 | **100% Local** (DuckDB + Parquet for Bronze → Silver → Gold, local MLflow, local training). Serving is **FastAPI + Gradio in Docker**. CI/CD runs on **GitHub Actions** |
| Q2 | **Single model with an explicit "No history" bin**, plus `HAS_BUREAU_HISTORY` / `HAS_INTERNAL_HISTORY` flags. Missing aggregates are never zero-filled |
| OQ1 | **Local MLflow** (SQLite). The winning model gets the `@champion` alias, is exported, and is **baked into the Docker image** |
| D1 | 80/20 stratified dev/holdout split, seed 42 |
| D2 | PSI/CSI thresholds: < 0.10 stable · 0.10–0.25 watch · > 0.25 action |
| D4 | Calibration: sigmoid vs isotonic chosen by inner CV; a tie goes to sigmoid |
| D5 | WoE binning with `optbinning` (fallback: a small custom monotonic binner) |
| D6 | Feature screening: IV ≥ 0.02, \|ρ\| < 0.7, WoE sign consistent; final model ≤ 30 features |
| D7 | Scorecard scaling placeholder: 600 points at 50:1 odds, PDO 20 (👤 I can change it) |
| D8 | UI: **Gradio mounted inside FastAPI** (one container, one scoring path) |
| D10 | Cutoffs maximize expected P&L on dev out-of-fold predictions, subject to a referral-capacity cap. Business inputs (LGD, margin, referral cost, capacity) are 👤 mine to supply |
| D11 | Bureau `Sold` / `Bad debt` loans count in the total but not in the active/closed counts |
| D12 | Categoricals: WoE with in-fold rare-level grouping (scorecard), native categoricals (LGBM) |

---

## 3. System Architecture

```mermaid
flowchart LR
  K["Kaggle CSVs (8 tables + dictionary)"] -->|"data/raw/"| B["bronze/*.parquet (raw, explicit schema)"]
  subgraph ETL["Local ETL (DuckDB + Parquet)"]
    B --> SP["silver/split_manifest.parquet (dev/holdout)"]
    B --> S["silver/*.parquet (clean)"]
    S --> G["gold/model_features.parquet (1 row per SK_ID_CURR, no TARGET)"]
    S --> FA["gold/fairness_audit_slice.parquet"]
    S --> L["gold/labels.parquet"]
  end
  G --> T["Train: WoE scorecard + LightGBM challenger"]
  L --> T
  SP --> T
  subgraph LOCAL["Local MLflow (SQLite)"]
    T --> MF["mlflow.db -> @champion"]
    MF --> EXP["models/champion/ (exported)"]
  end
  subgraph SERVE["Docker image"]
    EXP --> API["FastAPI /score"]
    API --> UI["Gradio /ui"]
  end
  GH["GitHub Actions: lint, test, build, smoke"] --> SERVE
```

| Platform | Responsibility |
|---|---|
| Local ETL (DuckDB + Parquet) | Ingest `data/raw/`, data-quality checks, dev/holdout split, Silver, Gold (`data/gold/v1/`) |
| Local ML (uv, Python 3.13) | Dev-only EDA, model training and CV, calibration, MLflow tracking, champion selection, holdout evaluation |
| Docker | FastAPI scoring API + Gradio UI. Model baked in; Gold lookup snapshot mounted at runtime |
| GitHub Actions | Ruff, pytest, Docker build, container smoke test (`/health` + score on a synthetic fixture) |

> **Data licensing:** Kaggle competition data and anything derived from it (including the Gold snapshot) is **never committed or pushed in an image**. CI uses synthetic fixtures only. The data is mounted locally when running the demo.

---

## 4. Repository Structure (simple, modern)

```text
home-credit-risk-scorecard/
├── conf/
│   └── config.yaml            # paths, seed, split ratio, feature list, protected attrs, business params
├── data/
│   ├── raw/                   # untouched Kaggle CSVs (git-ignored)
│   ├── bronze/                # schema-enforced Parquet (git-ignored)
│   ├── silver/                # split_manifest + cleaned Parquet + DQ report (git-ignored)
│   └── gold/                  # model_features, labels, fairness_audit_slice + MANIFEST.json (git-ignored)
├── scripts/
│   ├── run_etl.py             # CLI entrypoint: Bronze → Split/Silver → Gold
│   └── run_train.py           # CLI entrypoint: train scorecard + challenger, log to MLflow
├── src/
│   ├── data/
│   │   ├── bronze.py          # DuckDB/Parquet: data/raw/ CSV → bronze/*.parquet (explicit schemas)
│   │   ├── silver.py          # DuckDB/Parquet: split manifest FIRST, then Silver rules + DQ checks
│   │   └── load_data.py       # load Gold, verify MANIFEST, return dev/holdout (holdout locked)
│   ├── features/
│   │   ├── app_features.py    # PURE pandas: application cleaning + ratios (used by Gold AND API)
│   │   ├── aggregations.py    # DuckDB SQL: bureau + internal GROUP BY SK_ID_CURR
│   │   └── build_gold.py      # DuckDB/Parquet: join onto spine → gold/*.parquet + MANIFEST.json
│   ├── models/
│   │   ├── woe.py             # in-fold WoE binning + IV report
│   │   ├── scorecard.py       # LR on WoE + points scaling + scorecard table
│   │   ├── challenger.py      # LightGBM pipeline + tuning + calibration
│   │   ├── evaluate.py        # metrics, reliability curve, P&L cutoff optimizer
│   │   ├── explain.py         # reason codes (points or SHAP) → plain English
│   │   ├── monitoring.py      # PSI / CSI with frozen reference bins + disparate-impact table
│   │   └── train.py           # CV, fit, log to MLflow, register, export champion
│   ├── serving/
│   │   ├── model.py           # MLflow pyfunc: features → PD → score → tier → reasons
│   │   └── schemas.py         # pydantic input contract (application_* columns minus TARGET)
│   └── app/
│       ├── main.py            # FastAPI: /health, /score (CSV), /applicant/{id}; mounts Gradio at /ui
│       └── ui.py              # Gradio: batch upload + cutoff sliders + tier mix; applicant drill-down
├── models/champion/           # exported MLflow model (small, committed; no data inside)
├── notebooks/
│   └── eda_dev_only.ipynb     # EDA on dev split only
├── tests/
│   ├── fixtures/              # tiny synthetic tables with hand-calculated answers
│   ├── test_app_features.py
│   ├── test_leakage.py        # in-fold invariance + label-shuffle test
│   ├── test_woe_scorecard.py
│   ├── test_monitoring.py
│   └── test_api.py            # contract + parity + /health
├── visuals/                   # EDA, reliability, & drift figures
├── docs/
│   ├── architecture.md        # this file
│   └── model_card.md          # Day 7: data, method, performance, limitations, fairness
├── .github/workflows/ci.yml
├── Dockerfile
├── pyproject.toml
└── README.md
```

**Rules:** each module stays under about 150 lines. All tunables live in `conf/config.yaml`, with no magic numbers. `data/` and `mlflow.db` / `mlruns/` stay git-ignored.

**Dependencies to add on Day 1** (👤 approve): `duckdb`, `pyyaml`, `pyarrow`, `optbinning`, `gradio`, `matplotlib`, `python-multipart`. Tooling outside the venv: Kaggle CLI, Docker Desktop.

---

## 5. Data Lineage & Schema Contract

| Source | Grain | Silver rules (fixed in advance, learned from no data) | Gold group | Tag |
|---|---|---|---|---|
| `application_train/test` | `SK_ID_CURR` | PK unique · `DAYS_EMPLOYED == 365243` → NULL + `FLAG_DAYS_EMPLOYED_ANOM` · `XNA` → NULL/explicit category (no rows dropped) · `AMT_INCOME_TOTAL > 0` · `TARGET` routed to `gold.labels` | A. Application | Application / External (EXT_SOURCE, inquiries) |
| `bureau` | `SK_ID_BUREAU` | PK unique · `CREDIT_ACTIVE` domain · `DAYS_CREDIT ≤ 0` | B. Bureau | External |
| `bureau_balance` | `SK_ID_BUREAU`, `MONTHS_BALANCE` | `STATUS` → ordinal DPD bucket (`X` → NULL) · orphans excluded | B. Bureau | External |
| `previous_application` | `SK_ID_PREV` | `365243` → NULL in the 5 `DAYS_*` columns · `XNA/XAP` → explicit category | C. Internal | Internal |
| `installments_payments` | installment (after R4 roll-up) | dedupe exact rows · sum partial payments | C. Internal | Internal |
| `POS_CASH_balance` | `SK_ID_PREV`, `MONTHS_BALANCE` | key unique · `SK_DPD ≥ 0` | C. Internal | Internal |
| `credit_card_balance` | `SK_ID_PREV`, `MONTHS_BALANCE` | limit = 0 → utilization NULL | C. Internal | Internal |

### Feature catalogue (38 candidates → ≤ 30 after in-fold screening)

| Group | Features |
|---|---|
| A. Application | `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `GOODS_CREDIT_RATIO`, `CREDIT_TERM`, `EMPLOYED_AGE_RATIO`, `FLAG_DAYS_EMPLOYED_ANOM`, `AGE_YEARS`, `EXT_SOURCE_1/2/3`, `EXT_SOURCE_MEAN`, `EXT_SOURCE_MIN`, `NAME_EDUCATION_TYPE`, `NAME_INCOME_TYPE`, `REGION_RATING_CLIENT_W_CITY`, `BUREAU_INQUIRIES_12M` |
| B. External bureau | `BUREAU_LOAN_COUNT`, `BUREAU_ACTIVE_COUNT`, `BUREAU_CLOSED_COUNT`, `BUREAU_DEBT_CREDIT_RATIO`, `BUREAU_MAX_OVERDUE_DAYS`, `BUREAU_DAYS_SINCE_LAST_CREDIT`, `BB_WORST_STATUS_12M`, `HAS_BUREAU_HISTORY` |
| C. Internal behaviour | `PREV_APP_COUNT`, `PREV_APPROVAL_RATE`, `PREV_REFUSAL_RATE`, `PREV_DAYS_SINCE_LAST_DECISION`, `PREV_CREDIT_TO_APPLICATION_MEAN`, `INST_PAYMENT_DIFF_VAR_12M`, `INST_LATE_RATE_12M`, `INST_MAX_DPD_12M`, `INST_UNDERPAYMENT_RATE_12M`, `POS_MAX_DPD`, `CC_UTILIZATION_MEAN_12M`, `CC_UTILIZATION_MAX_12M`, `CC_MAX_DPD`, `HAS_INTERNAL_HISTORY` |
| Monitoring only (never model inputs) | `CODE_GENDER`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN` |

Aggregates use only records from before the application (`DAYS_*` / `MONTHS_BALANCE` ≤ 0). Gold is **stateless**: no population statistics are used, so building it over train and test applicants together is safe.

### Preventing train-serve skew

1. **One code path for application features.** `hcrisk.app_features` is pure pandas. `build_gold.py` calls it to build Gold, and the API calls the **same function** on uploaded CSVs.
2. **Everything fitted lives inside the model.** Imputation, WoE bins, the calibrator, score scaling and tier cutoffs ship inside the MLflow pyfunc. The app never refits anything.
3. **Input contract.** Pydantic validates uploaded CSVs against the `application_*` schema (no `TARGET`). Missing or wrongly typed columns are rejected.
4. **History lookup.** Bureau and internal aggregates are looked up by `SK_ID_CURR` in the mounted Gold snapshot. Applicants who aren't found go down the same **"No history"** path as in training. The output includes `history_status`.
5. **Version guard.** The API refuses to start if the snapshot `feature_version` ≠ the model's `feature_version`.
6. **Parity test.** Batch-scoring the holdout offline and scoring it through the API must agree, with max |ΔPD| < 1e-9.

---

## 6. Modeling & Governance

| Item | Approach |
|---|---|
| Baseline / champion candidate | WoE (optbinning, monotonic, missing bin) → IV screen → logistic regression → points scorecard (D7) |
| Challenger | LightGBM, small random search (≤ 30 trials) with inner CV, no reweighting (R5), calibrated with `FrozenEstimator` (R6) |
| Validation | 5-fold stratified CV on dev. **One** locked holdout evaluation |
| Champion rule (fixed before seeing the holdout) | Prefer the scorecard unless LightGBM improves dev OOF PR-AUC by ≥ 0.01 **and** Brier is no worse. 👤 Final sign-off |
| Tracking | Local MLflow (`sqlite:///mlflow.db`): params, metrics, reliability plot, IV table, signature, `feature_version`, split hash |
| Registry | `models:/home_credit_pd@champion`, exported to `models/champion/` for Docker |
| Explainability | Scorecard: points below max per characteristic. LGBM: SHAP on raw margin. Top 4 drivers mapped to plain-English reasons |
| Fairness | Disparate-impact ratio of approval rates by gender, family status and child-count bands (monitoring only) |
| Monitoring | PSI (score) and CSI (features) for `application_test` vs dev reference using frozen bins. Optional synthetic stress demo (R8) |

---

## 7. Anti-Leakage Checklist

| # | Check | Verified by |
|---|---|---|
| L1 | Split is the **first** operation on `application_train`, stratified 80/20, seed 42, before any EDA | `silver.split_manifest` + hash in MANIFEST |
| L2 | Dev ∩ holdout = ∅. Union = all train IDs. Default-rate gap < 0.2 pp | Silver DQ check + `data.py` assertion |
| L3 | `application_test` is used only for inference, drift checks and the demo | Code review |
| L4 | EDA and IV previews read **dev only** | Notebook uses `data.load_dev()` |
| L5 | Silver/Gold rules are fixed and stateless (no quantile capping, scaling or imputation) | Review + `test_app_features.py` |
| L6 | Gold contains no `TARGET`. One row per `SK_ID_CURR` | Export manifest check in `data.py` |
| L7 | Imputer, WoE binning, feature screening and calibrator are all refit **inside each fold** (one sklearn Pipeline) | `test_leakage.py`: changing validation-fold data leaves the fitted state unchanged |
| L8 | Label-shuffle sanity check: CV ROC-AUC ≈ 0.50 ± 0.02 | `test_leakage.py` |
| L9 | Calibrator is never fitted on the validation fold or the holdout | `test_leakage.py` + code review |
| L10 | Cutoffs are chosen on dev out-of-fold predictions and only **validated** on the holdout | `evaluate.py` + MLflow tags |
| L11 | Holdout is read once, via `load_holdout(unlock=True)`, and every access is tagged in MLflow | MLflow run tags |
| L12 | PSI/CSI bins are frozen from the dev reference | `test_monitoring.py` |

---

## 8. Human ↔ AI Agent Operating Model

| 👤 Human always owns | 🤖 Agent can own |
|---|---|
| Business inputs (LGD, margin, referral cost, capacity), cutoffs, scaling | Drafting modules and tests from this spec |
| Feature and fairness policy, champion sign-off | Refactors, docstrings, model card / README drafts |
| Kaggle and GitHub account actions and secrets | Running ruff and pytest, fixing failures |
| **Unlocking the holdout** | First-pass PR review and leakage-pattern scan |
| Merging PRs | CI and Docker config |

**Workflow per task:** 👤 write a brief (spec section + acceptance gate) → 🤖 implement it on a branch, with tests → 👤 review the diff and test output → merge. One day ≈ one branch / PR.

**Brief template:** *"Implement `<module>` per architecture.md §X. Inputs: … Outputs: … Must pass: `<tests>`. Must not: read the holdout or labels in Gold, add dependencies, or hard-code parameters."*

---

## 9. 7-Day Roadmap

### Day 1: Setup, Bronze, Split, Silver
| Step | Owner | Task | Done when |
|---|---|---|---|
| 1.1 | 👤 | Download the 8 CSVs + data dictionary into `data/raw/` | 9 files in `data/raw/` |
| 1.2 | 🤖 | Scaffold the repo (§4), `config.yaml`, ruff/pytest config, CI skeleton. Add the approved dependencies | CI is green |
| 1.3 | 🤖 | `bronze.py` with explicit schemas and row-count reconciliation | Bronze counts = CSV counts |
| 1.4 | 🤖 | `silver.py`: split manifest **first**, then the Silver rules (§5) and DQ checks | L1 and L2 pass |
| 1.5 | 👤 | Run Bronze & Silver locally, review the DQ output, approve the Silver rules | Merged PR |

### Day 2: Gold Features & Export
| Step | Owner | Task | Done when |
|---|---|---|---|
| 2.1 | 🤖 | `app_features.py` (pure pandas) + `test_app_features.py` on fixtures | Tests pass locally |
| 2.2 | 🤖 | `aggregations.py`: bureau + internal Spark SQL (R4 roll-up, 12-month windows, has-history flags) | Hand-checked on a sample of 5 IDs |
| 2.3 | 🤖 | `build_gold.py`: join onto the application spine, write `gold/*.parquet` + `MANIFEST.json` | One row per ID, no TARGET |
| 2.4 | 👤 | Run Gold build locally to `data/gold/v1/`, spot-check 5 applicants | `data.py` manifest check passes |

### Day 3: Dev-Only EDA & WoE Scorecard
| Step | Owner | Task | Done when |
|---|---|---|---|
| 3.1 | 🤖 | `data.py` (dev loader, locked holdout) + `eda_dev_only.ipynb` skeleton | L4 |
| 3.2 | 👤 | Do the EDA: interpret distributions, IV, signs; flag nonsensical features | Notes in the notebook |
| 3.3 | 🤖 | `woe.py` + `scorecard.py` + `test_leakage.py` + `test_woe_scorecard.py` | L7 and L8 pass |
| 3.4 | 👤 | Review the bins for business sense; confirm or adjust D7 scaling | Scorecard table approved |

### Day 4: Challenger, Calibration, MLflow
| Step | Owner | Task | Done when |
|---|---|---|---|
| 4.1 | 🤖 | `challenger.py`: LightGBM + inner-CV tuning + `FrozenEstimator` calibration | L9 |
| 4.2 | 🤖 | `evaluate.py` metrics + reliability plots. `train.py` logs both models to MLflow | Both runs visible in `mlflow ui` |
| 4.3 | 👤 | Compare dev out-of-fold results in the MLflow UI; apply the champion rule (§6) **before** the holdout | Decision noted |

### Day 5: Business Cutoffs, Holdout, Explainability
| Step | Owner | Task | Done when |
|---|---|---|---|
| 5.1 | 👤 | Supply LGD, margin, referral cost and capacity in `config.yaml` | Values committed |
| 5.2 | 🤖 | P&L cutoff optimizer on dev out-of-fold predictions | L10 |
| 5.3 | 👤 | **Unlock the holdout once**, run the final evaluation, sign off the champion, set the `@champion` alias | L11; holdout report saved |
| 5.4 | 🤖 | `explain.py` reason codes + `model.py` pyfunc (PD → score → tier → reasons); export `models/champion/` | Pyfunc loads and scores a fixture |
| 5.5 | 👤 | Approve the plain-English reason-code wording | Merged PR |

### Day 6: Monitoring, API, UI, Docker
| Step | Owner | Task | Done when |
|---|---|---|---|
| 6.1 | 🤖 | `monitoring.py`: PSI/CSI on `application_test` + disparate-impact table + `test_monitoring.py` | L12 |
| 6.2 | 🤖 | `app/main.py`, `schemas.py`, `ui.py` (upload, two cutoff sliders, tier mix and P&L, drill-down) | `test_api.py` passes, including parity |
| 6.3 | 🤖 | `Dockerfile` (python:3.13-slim + libgomp1, uv, non-root user, model baked in, data mounted) | `docker run` → `/health` OK |
| 6.4 | 👤 | Click-test the UI with the `application_test` batch; review the fairness and drift results | Screenshots taken |

### Day 7: CI/CD, Docs, Polish
| Step | Owner | Task | Done when |
|---|---|---|---|
| 7.1 | 🤖 | Finish `ci.yml`: ruff → pytest → docker build → container smoke test on the synthetic fixture. Optional GHCR push on tag (model only, no data) | Green on `main` |
| 7.2 | 🤖 | Draft `model_card.md` (data, method, metrics, calibration, fairness, R2 limitation) and `README.md` (story, screenshots, how to run) | Drafts in a PR |
| 7.3 | 👤 | Final review, edit the narrative, tag `v1.0.0` | Release published |

> **Buffer:** if a day slips, cut in this order: the optional stress demo (R8) → GHCR push → LightGBM tuning depth. **Never cut:** the leakage tests, the locked holdout, or calibration.

---

## 10. Risks & Limitations

| Risk | Mitigation |
|---|---|
| No out-of-time validation (R2) | Stated in the model card. Out-of-sample holdout only |
| Free Edition compute quota and serverless limits | Small notebooks, simple Spark SQL, Gold exported once per version |
| Local pandas/DuckDB type mismatch | `app_features.py` uses only basic pandas/numpy. Spot-check parity on `data/gold/v1/` (step 2.4) |
| Low measured drift (R8) | Report it honestly. Optional labelled synthetic stress demo |
| Age is a sensitive attribute | Banded, justification documented, monitored in the fairness table |
| Kaggle data redistribution | No data or derived snapshots in git, CI or images |
