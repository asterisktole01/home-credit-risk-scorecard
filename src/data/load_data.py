"""Safe Gold data loader with MANIFEST verification and locked holdout access."""

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.data.bronze import load_config


def _q(path: Path) -> str:
    return str(path).replace("'", "''")


def verify_gold_manifest(gold_dir: Path, silver_dir: Path) -> dict[str, Any]:
    """Verify Gold MANIFEST.json against split_manifest SHA-256 and L6 TARGET exclusion."""
    manifest_path = gold_dir / "MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Gold MANIFEST.json not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("contains_target"):
        raise ValueError("L6 violation: Gold MANIFEST indicates TARGET is present")

    actual_sha = hashlib.sha256((silver_dir / "split_manifest.parquet").read_bytes()).hexdigest()
    if manifest.get("split_manifest_sha256") != actual_sha:
        raise ValueError("L1 violation: split_manifest SHA-256 mismatch vs Gold MANIFEST")
    return manifest


def _load_split(
    config_path: Path, split_name: str
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    cfg = load_config(config_path)
    gold_dir = Path(cfg["paths"]["gold_dir"])
    silver_dir = Path(cfg["paths"]["silver_dir"])
    id_col = str(cfg["split"]["id_col"])
    target_col = str(cfg["split"]["stratify_col"])

    verify_gold_manifest(gold_dir, silver_dir)

    feat_pq = _q(gold_dir / "model_features.parquet")
    lbl_pq = _q(gold_dir / "labels.parquet")
    fair_pq = _q(gold_dir / "fairness_audit_slice.parquet")
    split_pq = _q(silver_dir / "split_manifest.parquet")

    with duckdb.connect(database=":memory:") as con:
        x_df = con.execute(
            f"SELECT f.* FROM read_parquet('{feat_pq}') f "
            f"INNER JOIN read_parquet('{split_pq}') s ON f.{id_col} = s.{id_col} "
            f"WHERE s.split = '{split_name}' ORDER BY f.{id_col}"
        ).df()
        y_df = con.execute(
            f"SELECT l.{id_col}, l.{target_col} FROM read_parquet('{lbl_pq}') l "
            f"INNER JOIN read_parquet('{split_pq}') s ON l.{id_col} = s.{id_col} "
            f"WHERE s.split = '{split_name}' ORDER BY l.{id_col}"
        ).df()
        audit_df = con.execute(
            f"SELECT a.* FROM read_parquet('{fair_pq}') a "
            f"INNER JOIN read_parquet('{split_pq}') s ON a.{id_col} = s.{id_col} "
            f"WHERE s.split = '{split_name}' ORDER BY a.{id_col}"
        ).df()

    if not (
        x_df[id_col].equals(y_df[id_col]) and x_df[id_col].equals(audit_df[id_col])
    ):
        raise ValueError("Row alignment mismatch across Gold features, labels, and fairness slice")

    return x_df.drop(columns=[id_col]), y_df[target_col].astype("int64"), audit_df


def load_dev(
    config_path: Path = Path("conf/config.yaml"),
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load Development (80%) features, labels, and isolated fairness slice."""
    return _load_split(config_path, "dev")


def load_holdout(
    config_path: Path = Path("conf/config.yaml"),
    *,
    unlock: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load Holdout (20%) ONLY when explicitly unlocked by human sign-off (Check L11)."""
    if not unlock:
        raise PermissionError(
            "Holdout set is LOCKED. Pass unlock=True only for final human-approved evaluation."
        )
    return _load_split(config_path, "holdout")
