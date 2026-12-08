"""Unit tests for Silver layer split manifest, §5 deterministic rules, and DQ checks."""

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml

from src.data.silver import build_silver_tables, create_split_manifest, run_silver

SPLIT_CFG = {"seed": 42, "holdout_ratio": 0.20, "stratify_col": "TARGET", "id_col": "SK_ID_CURR"}


def _write_synthetic_bronze(bronze_dir: Path) -> None:
    bronze_dir.mkdir(parents=True, exist_ok=True)
    n = 50
    pd.DataFrame({
        "SK_ID_CURR": list(range(1, n + 1)),
        "TARGET": [1 if i % 5 == 0 else 0 for i in range(n)],
        "CODE_GENDER": ["XNA"] + ["F"] * (n - 1),
        "AMT_INCOME_TOTAL": [100_000.0] * n,
        "DAYS_EMPLOYED": [365243] + [-500] * (n - 1),
    }).to_parquet(bronze_dir / "application_train.parquet", index=False)

    pd.DataFrame({
        "SK_ID_CURR": [101, 102],
        "CODE_GENDER": ["XNA", "M"],
        "AMT_INCOME_TOTAL": [80_000.0, 120_000.0],
        "DAYS_EMPLOYED": [365243, -1000],
    }).to_parquet(bronze_dir / "application_test.parquet", index=False)

    pd.DataFrame({
        "SK_ID_BUREAU": [10, 11, 12],
        "SK_ID_CURR": [1, 1, 2],
        "CREDIT_ACTIVE": ["Active", "Active", "Closed"],
        "DAYS_CREDIT": [-100, 5, 0],
    }).to_parquet(bronze_dir / "bureau.parquet", index=False)

    pd.DataFrame({
        "SK_ID_BUREAU": [10, 10, 10, 10, 999],
        "MONTHS_BALANCE": [-1, -2, -3, 1, -1],
        "STATUS": ["C", "X", "3", "0", "1"],
    }).to_parquet(bronze_dir / "bureau_balance.parquet", index=False)

    pd.DataFrame({
        "SK_ID_PREV": [201, 202],
        "SK_ID_CURR": [1, 2],
        "DAYS_FIRST_DRAWING": [365243, -90],
        "DAYS_TERMINATION": [365243, -30],
        "NAME_CASH_LOAN_PURPOSE": ["XNA", "XAP"],
    }).to_parquet(bronze_dir / "previous_application.parquet", index=False)

    pd.DataFrame({
        "SK_ID_PREV": [201, 201, 201],
        "SK_ID_CURR": [1, 1, 1],
        "NUM_INSTALMENT_VERSION": [1.0, 1.0, 2.0],
        "NUM_INSTALMENT_NUMBER": [1, 1, 1],
        "DAYS_INSTALMENT": [-30.0, -30.0, -30.0],
        "DAYS_ENTRY_PAYMENT": [-32.0, -32.0, -29.0],
        "AMT_INSTALMENT": [500.0, 500.0, 500.0],
        "AMT_PAYMENT": [200.0, 200.0, 300.0],
    }).to_parquet(bronze_dir / "installments_payments.parquet", index=False)

    pd.DataFrame({
        "SK_ID_PREV": [201, 201],
        "SK_ID_CURR": [1, 1],
        "MONTHS_BALANCE": [-1, -2],
        "SK_DPD": [0, -1],
    }).to_parquet(bronze_dir / "POS_CASH_balance.parquet", index=False)

    pd.DataFrame({
        "SK_ID_PREV": [202, 202],
        "SK_ID_CURR": [2, 2],
        "MONTHS_BALANCE": [-1, -2],
        "AMT_BALANCE": [250.0, 100.0],
        "AMT_CREDIT_LIMIT_ACTUAL": [1000.0, 0.0],
    }).to_parquet(bronze_dir / "credit_card_balance.parquet", index=False)


def test_split_manifest_invariants_and_immutability(tmp_path: Path) -> None:
    """Verify L1/L2 stratified 80/20 split invariants and manifest immutability."""
    bronze_dir, silver_dir = tmp_path / "bronze", tmp_path / "silver"
    _write_synthetic_bronze(bronze_dir)

    dq1 = create_split_manifest(bronze_dir, silver_dir, SPLIT_CFG)
    assert dq1["created"] is True
    assert (dq1["dev_rows"], dq1["holdout_rows"]) == (40, 10)
    assert dq1["default_rate_gap_pp"] < 0.2

    dq2 = create_split_manifest(bronze_dir, silver_dir, {**SPLIT_CFG, "seed": 999})
    assert dq2["created"] is False
    assert dq2["sha256"] == dq1["sha256"]


def test_silver_deterministic_rules_and_dq(tmp_path: Path) -> None:
    """Verify all §5 deterministic Silver transformations and dq_report.json output."""
    bronze_dir, silver_dir = tmp_path / "bronze", tmp_path / "silver"
    _write_synthetic_bronze(bronze_dir)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "paths": {"bronze_dir": str(bronze_dir), "silver_dir": str(silver_dir)},
            "split": SPLIT_CFG,
        }),
        encoding="utf-8",
    )

    report = run_silver(cfg_path)
    assert json.loads((silver_dir / "dq_report.json").read_text(encoding="utf-8")) == report

    app = pd.read_parquet(silver_dir / "application_train.parquet").sort_values("SK_ID_CURR")
    assert pd.isna(app.iloc[0]["DAYS_EMPLOYED"]) and app.iloc[0]["FLAG_DAYS_EMPLOYED_ANOM"] == 1
    assert pd.isna(app.iloc[0]["CODE_GENDER"]) and app.iloc[1]["FLAG_DAYS_EMPLOYED_ANOM"] == 0

    bu = pd.read_parquet(silver_dir / "bureau.parquet")
    assert set(bu["SK_ID_BUREAU"]) == {10, 12}

    bb = pd.read_parquet(silver_dir / "bureau_balance.parquet").sort_values("MONTHS_BALANCE")
    assert list(bb["MONTHS_BALANCE"]) == [-3, -2, -1]
    assert bb.iloc[0]["STATUS_DPD"] == 3 and pd.isna(bb.iloc[1]["STATUS_DPD"])
    assert bb.iloc[2]["STATUS_DPD"] == 0

    prev = pd.read_parquet(silver_dir / "previous_application.parquet").sort_values("SK_ID_PREV")
    assert pd.isna(prev.iloc[0]["DAYS_FIRST_DRAWING"]) and pd.isna(prev.iloc[0]["DAYS_TERMINATION"])
    assert list(prev["NAME_CASH_LOAN_PURPOSE"]) == ["XNA", "XAP"]

    inst = pd.read_parquet(silver_dir / "installments_payments.parquet")
    assert len(inst) == 1 and inst.iloc[0]["AMT_PAYMENT"] == pytest.approx(500.0)

    pos = pd.read_parquet(silver_dir / "POS_CASH_balance.parquet")
    assert len(pos) == 1 and pos.iloc[0]["SK_DPD"] == 0

    cc = pd.read_parquet(silver_dir / "credit_card_balance.parquet").sort_values("MONTHS_BALANCE")
    assert pd.isna(cc.iloc[0]["CC_UTILIZATION"])
    assert cc.iloc[1]["CC_UTILIZATION"] == pytest.approx(0.25)


def test_silver_dq_rejects_bad_income_or_duplicate_pk(tmp_path: Path) -> None:
    """Verify duplicate primary keys and non-positive income fail DQ checks."""
    bronze_dir, silver_dir = tmp_path / "bronze", tmp_path / "silver"
    _write_synthetic_bronze(bronze_dir)

    bad_test = pd.read_parquet(bronze_dir / "application_test.parquet")
    bad_test.loc[0, "AMT_INCOME_TOTAL"] = 0.0
    bad_test.to_parquet(bronze_dir / "application_test.parquet", index=False)
    with duckdb.connect(":memory:") as con, pytest.raises(ValueError, match="AMT_INCOME_TOTAL"):
        build_silver_tables(con, bronze_dir, silver_dir)

    dup_train = pd.concat([
        pd.read_parquet(bronze_dir / "application_train.parquet"),
        pd.read_parquet(bronze_dir / "application_train.parquet").iloc[[0]],
    ])
    dup_train.to_parquet(bronze_dir / "application_train.parquet", index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        create_split_manifest(bronze_dir, silver_dir, SPLIT_CFG)
