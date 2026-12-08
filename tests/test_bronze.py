"""Unit tests for Bronze layer ingestion (src/data/bronze.py)."""

from pathlib import Path

import duckdb
import pytest
import yaml

from src.data.bronze import TABLE_SCHEMAS, ingest_table, run_bronze_ingest


def _write_csv(path: Path, columns: list[str], rows: list[list[str]]) -> None:
    lines = [",".join(columns)] + [",".join(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_ingest_table_schema_and_reconciliation(tmp_path: Path) -> None:
    """Verify explicit schema types, null preservation, and row-count reconciliation."""
    csv_path = tmp_path / "bureau_balance.csv"
    pq_path = tmp_path / "bureau_balance.parquet"
    _write_csv(
        csv_path,
        ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
        [["1001", "-1", "C"], ["1002", "", ""]],
    )

    with duckdb.connect(database=":memory:") as con:
        csv_n, pq_n = ingest_table(
            con, csv_path, pq_path, TABLE_SCHEMAS["bureau_balance"]
        )
        assert (csv_n, pq_n) == (2, 2)
        assert pq_path.exists()

        pq_sql = str(pq_path).replace("'", "''")
        desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_sql}')").fetchall()
        col_types = {row[0]: row[1] for row in desc}
        assert col_types["SK_ID_BUREAU"] == "BIGINT"
        assert col_types["MONTHS_BALANCE"] == "INTEGER"
        assert col_types["STATUS"] == "VARCHAR"

        null_row = con.execute(
            f"SELECT MONTHS_BALANCE, STATUS FROM read_parquet('{pq_sql}') "
            "WHERE SK_ID_BUREAU = 1002"
        ).fetchone()
        assert null_row == (None, None)


def test_ingest_table_missing_file_raises(tmp_path: Path) -> None:
    """Verify missing raw CSV raises FileNotFoundError."""
    with duckdb.connect(database=":memory:") as con:
        with pytest.raises(FileNotFoundError):
            ingest_table(
                con,
                tmp_path / "missing.csv",
                tmp_path / "missing.parquet",
                TABLE_SCHEMAS["bureau_balance"],
            )


def test_run_bronze_ingest_all_tables(tmp_path: Path) -> None:
    """Verify run_bronze_ingest processes all 8 tables from config."""
    raw_dir = tmp_path / "raw"
    bronze_dir = tmp_path / "bronze"
    raw_dir.mkdir()

    for table_name, schema in TABLE_SCHEMAS.items():
        cols = list(schema.keys())
        row = [
            "1" if dtype in {"BIGINT", "INTEGER", "DOUBLE"} else "A"
            for dtype in schema.values()
        ]
        _write_csv(raw_dir / f"{table_name}.csv", cols, [row])

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"paths": {"raw_dir": str(raw_dir), "bronze_dir": str(bronze_dir)}}),
        encoding="utf-8",
    )

    counts = run_bronze_ingest(cfg_path)
    assert set(counts.keys()) == set(TABLE_SCHEMAS.keys())
    for table_name, (csv_n, pq_n) in counts.items():
        assert (csv_n, pq_n) == (1, 1)
        assert (bronze_dir / f"{table_name}.parquet").exists()
