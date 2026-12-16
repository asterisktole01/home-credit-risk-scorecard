"""Drift monitoring (PSI/CSI with frozen Dev bins) and post-hoc Disparate Impact (AIR)."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.bronze import load_config


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index using frozen quantile bins from reference (L12)."""
    ref = np.asarray(reference, dtype="float64")
    cur = np.asarray(current, dtype="float64")
    ref_obs = ref[~np.isnan(ref)]
    cur_obs = cur[~np.isnan(cur)]
    if len(ref_obs) == 0 or len(cur_obs) == 0:
        return 0.0

    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    inner_edges = np.unique(np.quantile(ref_obs, qs))
    edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))

    ref_counts = np.histogram(ref_obs, bins=edges)[0].astype("float64")
    cur_counts = np.histogram(cur_obs, bins=edges)[0].astype("float64")

    ref_pct = np.maximum(ref_counts / max(len(ref_obs), 1), 1e-6)
    cur_pct = np.maximum(cur_counts / max(len(cur_obs), 1), 1e-6)
    return round(float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), 6)


def classify_drift(
    psi_value: float,
    config_path: Path = Path("conf/config.yaml"),
) -> str:
    """Classify PSI/CSI into Stable (<0.10), Watch (0.10-0.25), or Action (>=0.25)."""
    mon = load_config(config_path)["monitoring"]
    if psi_value >= float(mon["psi_action"]):
        return "Action"
    if psi_value >= float(mon["psi_warn"]):
        return "Watch"
    return "Stable"


def compute_csi_table(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    config_path: Path = Path("conf/config.yaml"),
) -> pd.DataFrame:
    """Compute Characteristic Stability Index (CSI) across all numeric columns."""
    num_cols = ref_df.select_dtypes(include=[np.number]).columns.tolist()
    rows: list[dict[str, Any]] = []
    for col in num_cols:
        if col not in cur_df.columns:
            continue
        csi = compute_psi(ref_df[col].to_numpy(), cur_df[col].to_numpy())
        rows.append({
            "feature": col,
            "csi": csi,
            "status": classify_drift(csi, config_path=config_path),
        })
    return pd.DataFrame(rows).sort_values("csi", ascending=False).reset_index(drop=True)


def compute_fairness_air(
    y_prob: np.ndarray,
    audit_df: pd.DataFrame,
    approval_cutoff_pd: float,
    config_path: Path = Path("conf/config.yaml"),
    min_group_size: int = 200,
) -> pd.DataFrame:
    """Compute post-hoc Adverse Impact Ratio (AIR = group_approval / max_group_approval)."""
    min_air = float(load_config(config_path)["fairness"]["min_air"])
    work = pd.DataFrame({"approved": (np.asarray(y_prob) < approval_cutoff_pd).astype("float64")})
    work["CODE_GENDER"] = audit_df["CODE_GENDER"].fillna("Missing").astype(str).to_numpy()
    work["NAME_FAMILY_STATUS"] = (
        audit_df["NAME_FAMILY_STATUS"].fillna("Missing").astype(str).to_numpy()
    )
    work["CNT_CHILDREN_BAND"] = pd.cut(
        audit_df["CNT_CHILDREN"].fillna(0),
        bins=[-1, 0, 1, 2, 100],
        labels=["0", "1", "2", "3+"],
    ).astype(str)
    work["AGE_BAND"] = pd.cut(
        audit_df["AGE_YEARS"],
        bins=[0, 25, 35, 50, 65, 120],
        labels=["<=25", "26-35", "36-50", "51-65", "65+"],
    ).astype(str)

    rows: list[dict[str, Any]] = []
    for attr in ["CODE_GENDER", "NAME_FAMILY_STATUS", "CNT_CHILDREN_BAND", "AGE_BAND"]:
        grp = work.groupby(attr, observed=False)["approved"].agg(["count", "mean"])
        grp = grp[grp["count"] >= min_group_size]
        ref_rate = float(grp["mean"].max()) if len(grp) > 0 else 1.0
        for level, r in grp.iterrows():
            air = float(r["mean"]) / ref_rate if ref_rate > 0 else 1.0
            rows.append({
                "attribute": attr,
                "group": str(level),
                "count": int(r["count"]),
                "approval_rate": round(float(r["mean"]), 4),
                "AIR": round(air, 4),
                "passes_min_air": air >= min_air,
            })
    return pd.DataFrame(rows)
