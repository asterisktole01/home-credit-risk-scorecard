"""Silver layer ETL: immutable 80/20 split manifest first, then deterministic §5 rules + DQ."""

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.bronze import load_config

PREV_ANOM_COLS = (
    "DAYS_FIRST_DRAWING",
    "DAYS_FIRST_DUE",
    "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE",
    "DAYS_TERMINATION",
)
PK_COLS: dict[str, tuple[str, ...]] = {
    "application_train": ("SK_ID_CURR",),
    "application_test": ("SK_ID_CURR",),
    "bureau": ("SK_ID_BUREAU",),
    "bureau_balance": ("SK_ID_BUREAU", "MONTHS_BALANCE"),
    "previous_application": ("SK_ID_PREV",),
    "installments_payments": ("SK_ID_PREV", "NUM_INSTALMENT_NUMBER"),
    "POS_CASH_balance": ("SK_ID_PREV", "MONTHS_BALANCE"),
    "credit_card_balance": ("SK_ID_PREV", "MONTHS_BALANCE"),
}
STRICT_PK_TABLES = frozenset(
    {"application_train", "application_test", "bureau", "previous_application"}
)


def _q(path: Path) -> str:
    return str(path).replace("'", "''")


def create_split_manifest(
    bronze_dir: Path, silver_dir: Path, split_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Create (or load existing immutable) stratified 80/20 split manifest and verify L1/L2."""
    silver_dir.mkdir(parents=True, exist_ok=True)
    id_col, strat_col = str(split_cfg["id_col"]), str(split_cfg["stratify_col"])
    manifest_pq = silver_dir / "split_manifest.parquet"
    df = pd.read_parquet(
        bronze_dir / "application_train.parquet", columns=[id_col, strat_col]
    ).sort_values(id_col)
    if not df[id_col].is_unique:
        raise ValueError(f"Duplicate {id_col} in application_train.parquet")

    created = not manifest_pq.exists()
    if created:
        dev_ids, hold_ids = train_test_split(
            df[id_col].to_numpy(),
            test_size=float(split_cfg["holdout_ratio"]),
            random_state=int(split_cfg["seed"]),
            stratify=df[strat_col].to_numpy(),
        )
        manifest = pd.concat(
            [pd.DataFrame({id_col: dev_ids, "split": "dev"}),
             pd.DataFrame({id_col: hold_ids, "split": "holdout"})],
            ignore_index=True,
        ).sort_values(id_col)
        manifest.to_parquet(manifest_pq, index=False)
    else:
        manifest = pd.read_parquet(manifest_pq)

    dev_set = set(manifest.loc[manifest["split"] == "dev", id_col])
    hold_set = set(manifest.loc[manifest["split"] == "holdout", id_col])
    if dev_set & hold_set or (dev_set | hold_set) != set(df[id_col]) or len(manifest) != len(df):
        raise ValueError("L2 violation: split_manifest is not a disjoint partition of train IDs")

    merged = df.merge(manifest, on=id_col, how="inner")
    dev_rate = float(merged.loc[merged["split"] == "dev", strat_col].mean())
    hold_rate = float(merged.loc[merged["split"] == "holdout", strat_col].mean())
    gap_pp = abs(dev_rate - hold_rate) * 100.0
    if gap_pp >= 0.2:
        raise ValueError(f"L2 violation: default-rate gap {gap_pp:.4f} pp >= 0.2 pp")

    return {
        "created": created, "total_rows": len(manifest),
        "dev_rows": len(dev_set), "holdout_rows": len(hold_set),
        "dev_default_rate": round(dev_rate, 6), "holdout_default_rate": round(hold_rate, 6),
        "default_rate_gap_pp": round(gap_pp, 6),
        "sha256": hashlib.sha256(manifest_pq.read_bytes()).hexdigest(),
    }


def build_silver_tables(
    con: duckdb.DuckDBPyConnection, bronze_dir: Path, silver_dir: Path
) -> dict[str, dict[str, Any]]:
    """Apply fixed stateless §5 Silver rules to all 8 Bronze tables and run DQ checks."""
    silver_dir.mkdir(parents=True, exist_ok=True)
    b = {t: _q(bronze_dir / f"{t}.parquet") for t in PK_COLS}
    s = {t: _q(silver_dir / f"{t}.parquet") for t in PK_COLS}
    prev_cols = {
        r[0]
        for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{b['previous_application']}')"
        ).fetchall()
    }
    rep = [f"NULLIF({c}, 365243) AS {c}" for c in PREV_ANOM_COLS if c in prev_cols]
    app_sql = (
        "SELECT * REPLACE (NULLIF(DAYS_EMPLOYED, 365243) AS DAYS_EMPLOYED, "
        "NULLIF(CODE_GENDER, 'XNA') AS CODE_GENDER), "
        "CASE WHEN DAYS_EMPLOYED = 365243 THEN 1 ELSE 0 END AS FLAG_DAYS_EMPLOYED_ANOM "
        "FROM read_parquet('{src}')"
    )
    queries = {
        "application_train": app_sql.format(src=b["application_train"]),
        "application_test": app_sql.format(src=b["application_test"]),
        "bureau": f"SELECT * FROM read_parquet('{b['bureau']}') WHERE DAYS_CREDIT <= 0",
        "bureau_balance": (
            "SELECT bb.*, CASE bb.STATUS WHEN 'C' THEN 0 WHEN '0' THEN 0 WHEN '1' THEN 1 "
            "WHEN '2' THEN 2 WHEN '3' THEN 3 WHEN '4' THEN 4 WHEN '5' THEN 5 ELSE NULL END "
            f"AS STATUS_DPD FROM read_parquet('{b['bureau_balance']}') bb "
            f"SEMI JOIN read_parquet('{s['bureau']}') bu ON bb.SK_ID_BUREAU = bu.SK_ID_BUREAU "
            "WHERE bb.MONTHS_BALANCE <= 0"
        ),
        "previous_application": (
            f"SELECT {'* REPLACE (' + ', '.join(rep) + ')' if rep else '*'} "
            f"FROM read_parquet('{b['previous_application']}')"
        ),
        "installments_payments": (
            "SELECT SK_ID_PREV, SK_ID_CURR, MAX(NUM_INSTALMENT_VERSION) AS NUM_INSTALMENT_VERSION, "
            "NUM_INSTALMENT_NUMBER, MAX(DAYS_INSTALMENT) AS DAYS_INSTALMENT, "
            "MAX(DAYS_ENTRY_PAYMENT) AS DAYS_ENTRY_PAYMENT, MAX(AMT_INSTALMENT) AS AMT_INSTALMENT, "
            "SUM(AMT_PAYMENT) AS AMT_PAYMENT "
            f"FROM (SELECT DISTINCT * FROM read_parquet('{b['installments_payments']}')) "
            "GROUP BY SK_ID_PREV, SK_ID_CURR, NUM_INSTALMENT_NUMBER"
        ),
        "POS_CASH_balance": (
            f"SELECT * FROM read_parquet('{b['POS_CASH_balance']}') WHERE SK_DPD >= 0"
        ),
        "credit_card_balance": (
            "SELECT *, CASE WHEN AMT_CREDIT_LIMIT_ACTUAL > 0 "
            "THEN AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL "
            f"ELSE NULL END AS CC_UTILIZATION FROM read_parquet('{b['credit_card_balance']}')"
        ),
    }
    dq: dict[str, dict[str, Any]] = {}
    for t, sql in queries.items():
        con.execute(f"COPY ({sql}) TO '{s[t]}' (FORMAT PARQUET)")
        b_cnt = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{b[t]}')").fetchone()[0])  # type: ignore[index]
        pk_sql = ", ".join(PK_COLS[t])
        s_cnt, u_cnt = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT ({pk_sql})) FROM read_parquet('{s[t]}')"
        ).fetchone()  # type: ignore[misc]
        dups = int(s_cnt) - int(u_cnt)
        if t in STRICT_PK_TABLES and dups > 0:
            raise ValueError(f"Duplicate primary keys ({dups}) in silver.{t}")
        dq[t] = {"bronze_rows": b_cnt, "silver_rows": int(s_cnt), "duplicate_keys": dups}

    for t in ("application_train", "application_test"):
        bad = int(con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{s[t]}') "
            "WHERE AMT_INCOME_TOTAL IS NULL OR AMT_INCOME_TOTAL <= 0"
        ).fetchone()[0])  # type: ignore[index]
        if bad > 0:
            raise ValueError(f"Non-positive AMT_INCOME_TOTAL ({bad}) in {t}")
        dq[t]["non_positive_income"] = bad
    bad_act = int(con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{s['bureau']}') "
        "WHERE CREDIT_ACTIVE NOT IN ('Active', 'Closed', 'Sold', 'Bad debt')"
    ).fetchone()[0])  # type: ignore[index]
    if bad_act > 0:
        raise ValueError(f"Invalid CREDIT_ACTIVE ({bad_act}) in silver.bureau")
    dq["bureau"]["invalid_credit_active"] = bad_act
    return dq


def run_silver(config_path: Path = Path("conf/config.yaml")) -> dict[str, Any]:
    """Run split_manifest creation FIRST, then Silver table cleaning and DQ report output."""
    cfg = load_config(config_path)
    bronze_dir, silver_dir = Path(cfg["paths"]["bronze_dir"]), Path(cfg["paths"]["silver_dir"])
    split_dq = create_split_manifest(bronze_dir, silver_dir, cfg["split"])
    with duckdb.connect(database=":memory:") as con:
        tables_dq = build_silver_tables(con, bronze_dir, silver_dir)
    report = {"split_manifest": split_dq, "tables": tables_dq}
    (silver_dir / "dq_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_silver(), indent=2))
