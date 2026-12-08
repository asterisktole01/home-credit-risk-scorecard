# Workspace Engineering & Anti-Vibe-Coding Rules

This file governs all AI coding agents operating in this repository. The goal is **human-led engineering**—AI accelerates implementation, testing, and documentation, while the human retains architectural, statistical, and business ownership.

## 1. Execution Protocol
- **Plan Before Coding:** Before writing any code, list the exact file path, function signatures, inputs, and outputs, and wait for explicit human approval.
- **One Module at a Time:** Generate only one self-contained Python or SQL file per turn (keep modules concise, under ~150 lines) with type hints and clear docstrings.
- **No Silent Assumptions:** Never invent unapproved features, drop columns, change target definitions, alter business parameters, or add external libraries without asking first.
- **Config Over Hardcoding:** All paths, seeds, feature lists, protected attributes, and business parameters (`LGD`, margin, referral cost, capacity, PDO/base score) must live in `conf/config.yaml`—never hardcoded in `src/`.
- **Human-Gated Decisions:** Never autonomously unlock or evaluate the holdout set, choose probability cutoffs, approve fairness trade-offs, or commit credentials/data.

## 2. Data Leakage & Banking Governance Boundaries
- **Strict Split Isolation:** `application_train.csv` must be split into Development (80%) and Holdout Test (20%) sets (stratified, seed 42) **before** any EDA, imputation, WoE binning, or scaling. Never touch `application_test.csv` during training, feature selection, or validation.
- **Inside-Fold Fitting Only:** All imputers, encoders, WoE transformers, feature selectors, scalers, and probability calibrators (`CalibratedClassifierCV` using `FrozenEstimator` or internal `cv`, never deprecated `cv="prefit"`) must fit strictly inside cross-validation folds.
- **Protected Attribute Isolation:** Never include `CODE_GENDER`, `NAME_FAMILY_STATUS`, or `CNT_CHILDREN` in `gold.model_features`. Keep them strictly in `gold.fairness_audit_slice` for post-hoc Disparate Impact (`AIR >= 0.80`) checks. `AGE_YEARS` (derived from `DAYS_BIRTH`) is **kept** in `gold.model_features` as a banded WoE characteristic with documented justification, and is also monitored in `gold.fairness_audit_slice`.
- **Stateless Gold Layer:** Silver and Gold transformations must be deterministic and row/applicant-scoped (no population statistics, no `TARGET` column in `gold.model_features`).
- **Explicit Thin-File Handling:** Never zero-fill missing bureau or internal history counts/ratios. Preserve missingness for explicit `"No history"` WoE bins alongside `HAS_BUREAU_HISTORY` / `HAS_INTERNAL_HISTORY` flags.
- **Single Holdout Unlock:** Reading the holdout requires explicit human execution (`unlock=True`) and must be logged as an MLflow tag.
- **Data Licensing:** Never commit Kaggle CSVs, derived Parquet snapshots, or MLflow SQLite databases to Git, CI, or Docker images.

## 3. Environment & Testing
- **Stack:** Local Python 3.13 managed via `uv` (`pyproject.toml`), local MLflow (SQLite), FastAPI + mounted Gradio in Docker, GitHub Actions CI. Databricks Free Edition (serverless) is used strictly for Bronze → Silver → Gold ETL.
- **Testing:** Every transformation or feature module in `src/hcrisk/` must have a corresponding unit test in `tests/` verifying schema types, null handling, and zero future leakage (including in-fold fit invariance and label-shuffle sanity checks).
- **Quality Gates:** Before marking any module complete, run `uv run ruff check .` and `uv run pytest` and report the exact output.
- **Reference Spec:** Treat `docs/architecture.md` as the source of truth for schema contracts, feature definitions, and the 7-day plan.
