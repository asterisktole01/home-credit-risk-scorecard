"""Gold layer builder: join Group A/B/C features onto spine -> gold/*.parquet + MANIFEST."""

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.data.bronze import load_config
from src.features.aggregations import compute_bureau_aggregates, compute_internal_aggregates
from src.features.app_features import build_app_features


def build_gold(config_path: Path = Path("conf/config.yaml")) -> dict[str, Any]:
    """Build stateless Gold layer Parquet artifacts and MANIFEST.json."""
    cfg = load_config(config_path)
    silver_dir = Path(cfg["paths"]["silver_dir"])
    gold_dir = Path(cfg["paths"]["gold_dir"])
    gold_dir.mkdir(parents=True, exist_ok=True)

    id_col = str(cfg["split"]["id_col"])
    target_col = str(cfg["split"]["stratify_col"])
    protected_cols = list(cfg["fairness"]["protected_attributes"])
    feat_cfg = cfg["features"]
    all_features = (
        list(feat_cfg["application"])
        + list(feat_cfg["bureau"])
        + list(feat_cfg["internal"])
    )

    train_app = pd.read_parquet(silver_dir / "application_train.parquet")
    test_app = pd.read_parquet(silver_dir / "application_test.parquet")

    labels_df = (
        train_app[[id_col, target_col]].sort_values(id_col).reset_index(drop=True)
    )
    labels_df.to_parquet(gold_dir / "labels.parquet", index=False)

    spine_df = (
        pd.concat([train_app.drop(columns=[target_col]), test_app], ignore_index=True)
        .sort_values(id_col)
        .reset_index(drop=True)
    )
    if not spine_df[id_col].is_unique:
        raise ValueError(f"Duplicate {id_col} across combined train/test spine")

    app_feats = build_app_features(spine_df, config_path=config_path)
    with duckdb.connect(database=":memory:") as con:
        bu_feats = compute_bureau_aggregates(con, silver_dir, config_path=config_path)
        int_feats = compute_internal_aggregates(con, silver_dir, config_path=config_path)

    gold_df = (
        app_feats.merge(bu_feats, on=id_col, how="left")
        .merge(int_feats, on=id_col, how="left")
        .sort_values(id_col)
        .reset_index(drop=True)
    )
    gold_df["HAS_BUREAU_HISTORY"] = gold_df["HAS_BUREAU_HISTORY"].fillna(0).astype("int64")
    gold_df["HAS_INTERNAL_HISTORY"] = gold_df["HAS_INTERNAL_HISTORY"].fillna(0).astype("int64")

    ordered_cols = [id_col] + all_features
    gold_df = gold_df[ordered_cols]

    forbidden = (set(protected_cols) | {target_col}) & set(gold_df.columns)
    if forbidden:
        raise ValueError(f"Governance violation: forbidden columns in Gold: {forbidden}")
    gold_df.to_parquet(gold_dir / "model_features.parquet", index=False)

    fairness_df = spine_df[[id_col] + protected_cols].merge(
        gold_df[[id_col, "AGE_YEARS"]], on=id_col, how="inner"
    )
    fairness_df.to_parquet(gold_dir / "fairness_audit_slice.parquet", index=False)

    split_sha = hashlib.sha256((silver_dir / "split_manifest.parquet").read_bytes()).hexdigest()
    manifest = {
        "feature_version": str(feat_cfg["version"]),
        "total_applicants": len(gold_df),
        "train_applicants": len(labels_df),
        "test_applicants": len(test_app),
        "num_features": len(all_features),
        "feature_columns": all_features,
        "categorical_features": list(feat_cfg["categorical"]),
        "protected_attributes_excluded": protected_cols,
        "contains_target": target_col in gold_df.columns,
        "split_manifest_sha256": split_sha,
    }
    (gold_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    out = build_gold()
    print(json.dumps({k: v for k, v in out.items() if k != "feature_columns"}, indent=2))
