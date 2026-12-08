# Master Pipeline Study & Exercise Guide (`master_pipeline.ipynb`)

Use this checklist as you step through `notebooks/master_pipeline.ipynb` **cell-by-cell**.  
Goal: understand *why* each stage exists and practice writing small pieces of code yourself—without feeling overwhelmed.

---

## Stage 1 — Raw CSV to Bronze Parquet Ingestion
- **What to check:**
  - Confirm all 8 Parquet files are created in `data/bronze/`.
  - Verify `csv_count == parquet_count` for every table.
- **Exercise:**
  1. In a new scratch cell, load `data/bronze/application_train.parquet` with `pd.read_parquet(...)` and print `.shape`.
  2. Print the `dtypes` of `SK_ID_CURR`, `TARGET`, and `AMT_INCOME_TOTAL`.

---

## Stage 2 — Bronze Data Audit (Schema, Nulls, Duplicates & Sentinels)
- **What to check:**
  - Look at which columns have `365243` in `DAYS_EMPLOYED` or `XNA` in `CODE_GENDER`.
  - Note the top missing-value columns.
- **Exercise:**
  1. Count how many rows in `application_train` have `DAYS_EMPLOYED == 365243`.
  2. Check what `DAYS_EMPLOYED` looks like *without* those `365243` rows (`.min()`, `.median()`, `.max()`).

---

## Stage 3 — Immutable 80/20 Split Manifest & Silver Layer Cleaning
- **What to check:**
  - Confirm `dev_rows` (80%) and `holdout_rows` (20%) in `data/silver/dq_report.json`.
  - Confirm `default_rate_gap_pp` is near `0`.
- **Exercise:**
  1. Load `data/silver/application_train.parquet` and verify `365243` is gone and `FLAG_DAYS_EMPLOYED_ANOM` exists.
  2. Merge `application_train` with `data/silver/split_manifest.parquet` on `SK_ID_CURR` and filter to `split == "dev"`.

---

## Stage 4 — Dev-Only Exploratory Data Analysis
- **What to check:**
  - Confirm **only** `dev` rows are used here (never `holdout` or `application_test`).
  - Notice which features correlate with `TARGET` (e.g., `EXT_SOURCE_1/2/3`, `AGE_YEARS`).
- **Exercise:**
  1. Compute `AGE_YEARS = (-DAYS_BIRTH / 365.25).round(1)` on `dev`.
  2. Group `dev` by `NAME_CONTRACT_TYPE` and print the count and default rate (`TARGET.mean()`).
  3. Plot a simple histogram of `EXT_SOURCE_2` split by `TARGET == 0` vs `TARGET == 1`.

---

## Stage 5 — Gold Layer Feature Engineering
- **What to check:**
  - Understand the 3 feature groups:
    - **Group A:** Application-only features (computed live in Gradio).
    - **Group B:** Bureau history aggregations.
    - **Group C:** Internal loan/payment aggregations.
  - Confirm protected attributes (`CODE_GENDER`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN`) are **not** in `gold.model_features`.
- **Exercise:**
  1. Pick 1 Group A ratio (e.g., `CREDIT_INCOME_RATIO = AMT_CREDIT / AMT_INCOME_TOTAL`) and compute it on `dev`.
  2. Check how many `dev` applicants have `HAS_BUREAU_HISTORY == 0` (thin-file applicants).

---

## Stage 6 — Leak-Free In-Fold Model Pipelines
- **What to check:**
  - Understand why `Pipeline(...)` is used: all imputation, WoE binning, scaling, and calibration fit **inside** each CV fold.
  - Check how `"No history"` bins handle `NaN` without zero-filling.
- **Exercise:**
  1. In a scratch cell, build a mini `Pipeline` with `SimpleImputer(strategy="median")`, `StandardScaler()`, and `LogisticRegression()` on 3 numeric columns (`AMT_INCOME_TOTAL`, `AMT_CREDIT`, `EXT_SOURCE_2`).
  2. Fit it on `dev` and print `roc_auc_score(y_dev, pipe.predict_proba(X_dev)[:, 1])`.

---

## Stage 7 — 5-Fold Stratified Cross-Validation Training
- **What to check:**
  - Compare fold-by-fold scores for **Monotonic WoE Scorecard** vs **Calibrated LightGBM**.
  - Check if any fold has a big drop (variance).
- **Exercise:**
  1. Change `n_splits` in a small test or inspect the OOF (out-of-fold) predictions array—verify its length equals `len(dev)`.
  2. Print the mean and standard deviation of `ROC-AUC` across the 5 folds.

---

## Stage 8 — Model Evaluation & Champion Selection
- **What to check:**
  - Review the side-by-side table: `PR-AUC`, `ROC-AUC`, `Gini`, `KS`, `Brier`, and `Fairness AIR` (`>= 0.80`).
  - Inspect the ROC, PR, Calibration, and Score-distribution plots.
- **Exercise:**
  1. Write 2–3 sentences in a markdown cell explaining **which model you would pick as Champion and why** (accuracy vs. interpretability vs. fairness).

---

## Human-Gated Final Sign-Off
- **What to check:**
  - Keep `EXPORT_MODEL = False` until you are happy with Stage 8.
  - Never unlock the 20% holdout until your Champion model and cutoff are finalized.
