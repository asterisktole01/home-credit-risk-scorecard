"""DuckDB SQL Group B (bureau) and Group C (internal) applicant-level aggregations."""

from pathlib import Path

import duckdb
import pandas as pd

from src.data.bronze import load_config


def _q(path: Path) -> str:
    return str(path).replace("'", "''")


def compute_bureau_aggregates(
    con: duckdb.DuckDBPyConnection,
    silver_dir: Path,
    config_path: Path = Path("conf/config.yaml"),
) -> pd.DataFrame:
    """Compute Group B external bureau aggregates per SK_ID_CURR."""
    cfg = load_config(config_path)
    id_col = str(cfg["split"]["id_col"])
    expected_cols = [id_col] + list(cfg["features"]["bureau"])

    bu_pq = _q(silver_dir / "bureau.parquet")
    bb_pq = _q(silver_dir / "bureau_balance.parquet")
    sql = f"""
    WITH bb_12m AS (
        SELECT
            bu.SK_ID_CURR,
            MAX(bb.STATUS_DPD) AS BB_WORST_STATUS_12M
        FROM read_parquet('{bb_pq}') bb
        INNER JOIN read_parquet('{bu_pq}') bu
            ON bb.SK_ID_BUREAU = bu.SK_ID_BUREAU
        WHERE bb.MONTHS_BALANCE BETWEEN -12 AND 0
        GROUP BY bu.SK_ID_CURR
    ),
    bu_agg AS (
        SELECT
            SK_ID_CURR,
            CAST(COUNT(*) AS DOUBLE) AS BUREAU_LOAN_COUNT,
            CAST(COUNT(*) FILTER (WHERE CREDIT_ACTIVE = 'Active') AS DOUBLE)
                AS BUREAU_ACTIVE_COUNT,
            CAST(COUNT(*) FILTER (WHERE CREDIT_ACTIVE = 'Closed') AS DOUBLE)
                AS BUREAU_CLOSED_COUNT,
            SUM(AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(AMT_CREDIT_SUM), 0.0)
                AS BUREAU_DEBT_CREDIT_RATIO,
            CAST(MAX(CREDIT_DAY_OVERDUE) AS DOUBLE) AS BUREAU_MAX_OVERDUE_DAYS,
            CAST(-MAX(DAYS_CREDIT) AS DOUBLE) AS BUREAU_DAYS_SINCE_LAST_CREDIT
        FROM read_parquet('{bu_pq}')
        WHERE DAYS_CREDIT <= 0
        GROUP BY SK_ID_CURR
    )
    SELECT
        bu_agg.*,
        CAST(bb_12m.BB_WORST_STATUS_12M AS DOUBLE) AS BB_WORST_STATUS_12M,
        1 AS HAS_BUREAU_HISTORY
    FROM bu_agg
    LEFT JOIN bb_12m USING (SK_ID_CURR)
    """
    return con.execute(sql).df()[expected_cols]


def compute_internal_aggregates(
    con: duckdb.DuckDBPyConnection,
    silver_dir: Path,
    config_path: Path = Path("conf/config.yaml"),
) -> pd.DataFrame:
    """Compute Group C internal credit behaviour aggregates per SK_ID_CURR."""
    cfg = load_config(config_path)
    id_col = str(cfg["split"]["id_col"])
    expected_cols = [id_col] + list(cfg["features"]["internal"])

    prev_pq = _q(silver_dir / "previous_application.parquet")
    inst_pq = _q(silver_dir / "installments_payments.parquet")
    pos_pq = _q(silver_dir / "POS_CASH_balance.parquet")
    cc_pq = _q(silver_dir / "credit_card_balance.parquet")
    sql = f"""
    WITH prev_agg AS (
        SELECT
            SK_ID_CURR,
            CAST(COUNT(*) AS DOUBLE) AS PREV_APP_COUNT,
            AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1.0 ELSE 0.0 END)
                AS PREV_APPROVAL_RATE,
            AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1.0 ELSE 0.0 END)
                AS PREV_REFUSAL_RATE,
            CAST(-MAX(DAYS_DECISION) AS DOUBLE) AS PREV_DAYS_SINCE_LAST_DECISION,
            AVG(CASE WHEN AMT_APPLICATION > 0 THEN AMT_CREDIT / AMT_APPLICATION ELSE NULL END)
                AS PREV_CREDIT_TO_APPLICATION_MEAN
        FROM read_parquet('{prev_pq}')
        WHERE DAYS_DECISION <= 0
        GROUP BY SK_ID_CURR
    ),
    inst_agg AS (
        SELECT
            SK_ID_CURR,
            VAR_SAMP(AMT_PAYMENT - AMT_INSTALMENT) AS INST_PAYMENT_DIFF_VAR_12M,
            AVG(CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0.0 END)
                AS INST_LATE_RATE_12M,
            MAX(GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0.0)) AS INST_MAX_DPD_12M,
            AVG(CASE WHEN AMT_PAYMENT < AMT_INSTALMENT - 1e-6 THEN 1.0 ELSE 0.0 END)
                AS INST_UNDERPAYMENT_RATE_12M
        FROM read_parquet('{inst_pq}')
        WHERE DAYS_INSTALMENT BETWEEN -365 AND 0
        GROUP BY SK_ID_CURR
    ),
    pos_agg AS (
        SELECT
            SK_ID_CURR,
            CAST(MAX(SK_DPD) AS DOUBLE) AS POS_MAX_DPD
        FROM read_parquet('{pos_pq}')
        WHERE MONTHS_BALANCE <= 0
        GROUP BY SK_ID_CURR
    ),
    cc_agg AS (
        SELECT
            SK_ID_CURR,
            AVG(CASE WHEN MONTHS_BALANCE >= -12 THEN CC_UTILIZATION ELSE NULL END)
                AS CC_UTILIZATION_MEAN_12M,
            MAX(CASE WHEN MONTHS_BALANCE >= -12 THEN CC_UTILIZATION ELSE NULL END)
                AS CC_UTILIZATION_MAX_12M,
            CAST(MAX(SK_DPD) AS DOUBLE) AS CC_MAX_DPD
        FROM read_parquet('{cc_pq}')
        WHERE MONTHS_BALANCE <= 0
        GROUP BY SK_ID_CURR
    ),
    internal_ids AS (
        SELECT SK_ID_CURR FROM prev_agg
        UNION SELECT SK_ID_CURR FROM read_parquet('{inst_pq}')
        UNION SELECT SK_ID_CURR FROM pos_agg
        UNION SELECT SK_ID_CURR FROM cc_agg
    )
    SELECT
        ids.SK_ID_CURR,
        p.PREV_APP_COUNT,
        p.PREV_APPROVAL_RATE,
        p.PREV_REFUSAL_RATE,
        p.PREV_DAYS_SINCE_LAST_DECISION,
        p.PREV_CREDIT_TO_APPLICATION_MEAN,
        i.INST_PAYMENT_DIFF_VAR_12M,
        i.INST_LATE_RATE_12M,
        i.INST_MAX_DPD_12M,
        i.INST_UNDERPAYMENT_RATE_12M,
        pos.POS_MAX_DPD,
        cc.CC_UTILIZATION_MEAN_12M,
        cc.CC_UTILIZATION_MAX_12M,
        cc.CC_MAX_DPD,
        1 AS HAS_INTERNAL_HISTORY
    FROM internal_ids ids
    LEFT JOIN prev_agg p USING (SK_ID_CURR)
    LEFT JOIN inst_agg i USING (SK_ID_CURR)
    LEFT JOIN pos_agg pos USING (SK_ID_CURR)
    LEFT JOIN cc_agg cc USING (SK_ID_CURR)
    """
    return con.execute(sql).df()[expected_cols]
