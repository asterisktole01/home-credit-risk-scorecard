"""Bronze layer ingestion: raw Kaggle CSVs to schema-enforced Parquet via DuckDB."""

from pathlib import Path
from typing import Any

import duckdb
import yaml

TABLE_SCHEMAS: dict[str, dict[str, str]] = {
    "application_train": {
        "SK_ID_CURR": "BIGINT",
        "TARGET": "INTEGER",
        "NAME_CONTRACT_TYPE": "VARCHAR",
        "CODE_GENDER": "VARCHAR",
        "CNT_CHILDREN": "INTEGER",
        "AMT_INCOME_TOTAL": "DOUBLE",
        "AMT_CREDIT": "DOUBLE",
        "AMT_ANNUITY": "DOUBLE",
        "AMT_GOODS_PRICE": "DOUBLE",
        "DAYS_BIRTH": "INTEGER",
        "DAYS_EMPLOYED": "INTEGER",
        "DAYS_REGISTRATION": "DOUBLE",
        "DAYS_ID_PUBLISH": "INTEGER",
        "EXT_SOURCE_1": "DOUBLE",
        "EXT_SOURCE_2": "DOUBLE",
        "EXT_SOURCE_3": "DOUBLE",
    },
    "application_test": {
        "SK_ID_CURR": "BIGINT",
        "NAME_CONTRACT_TYPE": "VARCHAR",
        "CODE_GENDER": "VARCHAR",
        "CNT_CHILDREN": "INTEGER",
        "AMT_INCOME_TOTAL": "DOUBLE",
        "AMT_CREDIT": "DOUBLE",
        "AMT_ANNUITY": "DOUBLE",
        "AMT_GOODS_PRICE": "DOUBLE",
        "DAYS_BIRTH": "INTEGER",
        "DAYS_EMPLOYED": "INTEGER",
        "DAYS_REGISTRATION": "DOUBLE",
        "DAYS_ID_PUBLISH": "INTEGER",
        "EXT_SOURCE_1": "DOUBLE",
        "EXT_SOURCE_2": "DOUBLE",
        "EXT_SOURCE_3": "DOUBLE",
    },
    "bureau": {
        "SK_ID_CURR": "BIGINT",
        "SK_ID_BUREAU": "BIGINT",
        "CREDIT_ACTIVE": "VARCHAR",
        "CREDIT_CURRENCY": "VARCHAR",
        "DAYS_CREDIT": "INTEGER",
        "CREDIT_DAY_OVERDUE": "INTEGER",
        "DAYS_CREDIT_ENDDATE": "DOUBLE",
        "AMT_CREDIT_MAX_OVERDUE": "DOUBLE",
        "AMT_CREDIT_SUM": "DOUBLE",
        "AMT_CREDIT_SUM_DEBT": "DOUBLE",
        "AMT_CREDIT_SUM_LIMIT": "DOUBLE",
        "AMT_CREDIT_SUM_OVERDUE": "DOUBLE",
    },
    "bureau_balance": {
        "SK_ID_BUREAU": "BIGINT",
        "MONTHS_BALANCE": "INTEGER",
        "STATUS": "VARCHAR",
    },
    "previous_application": {
        "SK_ID_PREV": "BIGINT",
        "SK_ID_CURR": "BIGINT",
        "NAME_CONTRACT_TYPE": "VARCHAR",
        "AMT_ANNUITY": "DOUBLE",
        "AMT_APPLICATION": "DOUBLE",
        "AMT_CREDIT": "DOUBLE",
        "NAME_CONTRACT_STATUS": "VARCHAR",
        "DAYS_DECISION": "INTEGER",
    },
    "POS_CASH_balance": {
        "SK_ID_PREV": "BIGINT",
        "SK_ID_CURR": "BIGINT",
        "MONTHS_BALANCE": "INTEGER",
        "CNT_INSTALMENT": "DOUBLE",
        "CNT_INSTALMENT_FUTURE": "DOUBLE",
        "NAME_CONTRACT_STATUS": "VARCHAR",
        "SK_DPD": "INTEGER",
        "SK_DPD_DEF": "INTEGER",
    },
    "credit_card_balance": {
        "SK_ID_PREV": "BIGINT",
        "SK_ID_CURR": "BIGINT",
        "MONTHS_BALANCE": "INTEGER",
        "AMT_BALANCE": "DOUBLE",
        "AMT_CREDIT_LIMIT_ACTUAL": "DOUBLE",
        "AMT_DRAWINGS_CURRENT": "DOUBLE",
        "AMT_PAYMENT_TOTAL_CURRENT": "DOUBLE",
        "SK_DPD": "INTEGER",
        "SK_DPD_DEF": "INTEGER",
    },
    "installments_payments": {
        "SK_ID_PREV": "BIGINT",
        "SK_ID_CURR": "BIGINT",
        "NUM_INSTALMENT_VERSION": "DOUBLE",
        "NUM_INSTALMENT_NUMBER": "INTEGER",
        "DAYS_INSTALMENT": "DOUBLE",
        "DAYS_ENTRY_PAYMENT": "DOUBLE",
        "AMT_INSTALMENT": "DOUBLE",
        "AMT_PAYMENT": "DOUBLE",
    },
}


def load_config(config_path: Path = Path("conf/config.yaml")) -> dict[str, Any]:
    """Load YAML configuration from ``config_path``."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ingest_table(
    con: duckdb.DuckDBPyConnection,
    csv_path: Path,
    parquet_path: Path,
    schema: dict[str, str],
) -> tuple[int, int]:
    """Ingest a single CSV into Parquet with explicit column types and row-count check."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {csv_path}")

    types_sql = ", ".join(f"'{col}': '{dtype}'" for col, dtype in schema.items())
    csv_sql = str(csv_path).replace("'", "''")
    pq_sql = str(parquet_path).replace("'", "''")

    csv_count_row = con.execute(
        f"SELECT COUNT(*) FROM read_csv('{csv_sql}', header=true, types={{{types_sql}}})"
    ).fetchone()
    csv_count = int(csv_count_row[0]) if csv_count_row else 0

    con.execute(
        f"COPY (SELECT * FROM read_csv('{csv_sql}', header=true, types={{{types_sql}}})) "
        f"TO '{pq_sql}' (FORMAT PARQUET)"
    )

    pq_count_row = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{pq_sql}')"
    ).fetchone()
    pq_count = int(pq_count_row[0]) if pq_count_row else 0

    if csv_count != pq_count:
        raise ValueError(
            f"Row count mismatch for {csv_path.name}: csv={csv_count}, parquet={pq_count}"
        )
    return csv_count, pq_count


def run_bronze_ingest(
    config_path: Path = Path("conf/config.yaml"),
) -> dict[str, tuple[int, int]]:
    """Run Bronze ingestion for all Home Credit tables and return row-count reconciliation."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    bronze_dir = Path(cfg["paths"]["bronze_dir"])
    bronze_dir.mkdir(parents=True, exist_ok=True)

    reconciliation: dict[str, tuple[int, int]] = {}
    with duckdb.connect(database=":memory:") as con:
        for table_name, schema in TABLE_SCHEMAS.items():
            csv_path = raw_dir / f"{table_name}.csv"
            parquet_path = bronze_dir / f"{table_name}.parquet"
            reconciliation[table_name] = ingest_table(con, csv_path, parquet_path, schema)

    return reconciliation


if __name__ == "__main__":
    counts = run_bronze_ingest()
    for name, (csv_n, pq_n) in counts.items():
        print(f"{name}: csv={csv_n}, parquet={pq_n}")
