# Project TODO: 7-Day Anti-Vibe-Coding Workflow

> **Operating Rule:** You own architecture, data interpretation, business parameters, holdout evaluation, and PR merges. Agents draft one module at a time (≤150 lines) after you approve the plan, then write and run tests.

---

## Pre-Flight Alignment (Before Day 1)
| 👤 Human (You Own) | 🤖 AI Agent (Delegate & Review) |
|---|---|
| [x] Confirm `DAYS_BIRTH` / `AGE_YEARS` policy (keep `AGE_YEARS` as banded WoE; exclude gender, family status, children) | [x] Sync `docs/architecture.md` and `AGENTS.md` |
| [x] Approve new dependencies (`pyyaml`, `pyarrow`, `optbinning`, `gradio`, `matplotlib`, `python-multipart`) | [x] Add approved dependencies to `pyproject.toml` via `uv` |

---

## Day 1 — Local Bronze, Split Manifest & Silver
| 👤 Human (You Own) | 🤖 AI Agent (Delegate & Review) |
|---|---|
| [x] Download 8 CSVs + data dictionary into `data/raw/` | [x] Scaffold repo directories, `conf/config.yaml`, `ruff`/`pytest` config, and CI skeleton |
| [x] Run local Bronze ingest and verify row counts | [x] Implement `src/data/bronze.py` (DuckDB/Parquet ingest with explicit schemas + row-count reconciliation) |
| [x] Run Silver + split manifest, inspect DQ report, approve anomaly rules, and merge Day 1 PR | [x] Implement `src/data/silver.py` (immutable 80/20 split manifest **first**, then Silver rules + DQ checks) |
| [x] Review test output | [x] Write unit tests for Silver deterministic rules and split-manifest invariants |

---

## Day 2 — Gold Features & Local Snapshot
| 👤 Human (You Own) | 🤖 AI Agent (Delegate & Review) |
|---|---|
| [ ] Approve final Gold candidate feature list (`gold.model_features` vs `gold.fairness_audit_slice`) | [ ] Implement `src/features/app_features.py` (pure pandas) + `tests/test_app_features.py` |
| [ ] Spot-check 5 real applicants' aggregates against raw CSVs | [ ] Implement `src/features/aggregations.py` (DuckDB SQL: bureau, R4 installment roll-up, 12m windows, `HAS_*_HISTORY`) |
| [ ] Run Gold build locally to `data/gold/v1/` | [ ] Implement `src/features/build_gold.py` (1 row per `SK_ID_CURR`, no `TARGET`, `MANIFEST.json`) |
| [ ] Review diff & merge Day 2 PR | [ ] Implement `src/data/load_data.py` (manifest verification, `load_dev()`, locked `load_holdout()`) |

---

## Day 3 — Dev-Only EDA & Interpretable WoE Scorecard
| 👤 Human (You Own) | 🤖 AI Agent (Delegate & Review) |
|---|---|
| [ ] Run `eda_dev_only.ipynb`, interpret distributions/IV/monotonic signs, and flag weak or nonsensical features | [ ] Scaffold `notebooks/eda_dev_only.ipynb` wired strictly to `load_data.load_dev()` |
| [ ] Review WoE bin edges for business sense (including `"No history"` bins) | [ ] Implement `src/models/woe.py` (in-fold monotonic binning + IV report) |
| [ ] Confirm or adjust scorecard scaling in `conf/config.yaml` (default: 600 pts @ 50:1 odds, PDO 20) | [ ] Implement `src/models/scorecard.py` (LR on WoE + points table) |
| [ ] Inspect leakage test results and merge Day 3 PR | [ ] Write `tests/test_leakage.py` (in-fold invariance + label-shuffle AUC ≈ 0.50) & `tests/test_woe_scorecard.py` |

---

## Day 4 — Challenger Model, Calibration & MLflow
| 👤 Human (You Own) | 🤖 AI Agent (Delegate & Review) |
|---|---|
| [ ] Approve LightGBM search space and tuning budget (≤30 trials, inner CV, no class reweighting by default) | [ ] Implement `src/models/challenger.py` (LightGBM + inner-CV tuning + `FrozenEstimator` calibration) |
| [ ] Inspect dev OOF PR-AUC, ROC-AUC, Brier score, and reliability curves in `mlflow ui` | [ ] Implement `src/models/evaluate.py` (metrics + reliability curve data) |
| [ ] Apply pre-committed Champion rule on dev OOF **before** touching holdout | [ ] Implement `src/models/train.py` (runs both models, logs artifacts/signatures/hashes to local MLflow) |
| [ ] Review & merge Day 4 PR | [ ] Verify all unit tests + `ruff` pass |

---

## Day 5 — Business Cutoffs, Holdout Unlock & Explainability
| 👤 Human (You Own) | 🤖 AI Agent (Delegate & Review) |
|---|---|
| [ ] Supply business parameters in `conf/config.yaml`: `LGD`, interest margin, referral cost, referral capacity | [ ] Add P&L cutoff optimizer (`Cutoff_1`, `Cutoff_2`) on dev OOF to `src/models/evaluate.py` |
| [ ] **Execute the single locked holdout evaluation** (`unlock=True`) and sign off the `@champion` alias | [ ] Generate holdout evaluation summary & calibration report |
| [ ] Review and approve plain-English reason-code wording for adverse action / underwriting | [ ] Implement `src/models/explain.py` (points-below-max / raw-margin SHAP → top 4 plain-English reasons) |
| [ ] Review & merge Day 5 PR | [ ] Implement `src/serving/model.py` (MLflow pyfunc: features → PD → score → tier → reasons) & export `models/champion/` |

---

## Day 6 — Monitoring, FastAPI + Gradio & Docker
| 👤 Human (You Own) | 🤖 AI Agent (Delegate & Review) |
|---|---|
| [ ] Review PSI (score), CSI (features) on `application_test`, and Disparate Impact (`AIR >= 0.80`) audit results | [ ] Implement `src/models/monitoring.py` (frozen dev bins for PSI/CSI + fairness audit) & `tests/test_monitoring.py` |
| [ ] Click-test the Gradio UI with `application_test` batch CSV (cutoff sliders, tier mix, applicant drill-down) | [ ] Implement `src/serving/schemas.py`, `src/app/main.py` (FastAPI + mounted Gradio), and `src/app/ui.py` |
| [ ] Capture UI screenshots for `README.md` | [ ] Write `tests/test_api.py` (schema contract, `/health`, offline↔API parity `\|ΔPD\| < 1e-9`) |
| [ ] Verify local `docker run` with mounted Gold snapshot and merge Day 6 PR | [ ] Write `Dockerfile` (`python:3.13-slim`, `libgomp1`, non-root user, `models/champion/` baked in) |

---

## Day 7 — CI/CD, Model Card & Release
| 👤 Human (You Own) | 🤖 AI Agent (Delegate & Review) |
|---|---|
| [ ] Review CI pipeline execution on GitHub Actions | [ ] Finalize `.github/workflows/ci.yml` (`ruff` → `pytest` → `docker build` → container smoke test on synthetic fixtures) |
| [ ] Review and edit the narrative, limitations (no OOT validation), and fairness section | [ ] Draft `docs/model_card.md` and `README.md` (architecture, metrics, how to run, screenshots) |
| [ ] Tag `v1.0.0` release | [ ] Run final repo cleanliness check (no leaked data, no unused files, green CI) |
