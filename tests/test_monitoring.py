"""Unit tests for drift monitoring (PSI/CSI) and Disparate Impact (AIR)."""

import numpy as np
import pandas as pd

from src.models.monitoring import (
    classify_drift,
    compute_csi_table,
    compute_fairness_air,
    compute_psi,
)


def test_psi_stable_and_shifted_action() -> None:
    """Verify PSI is ~0 on identical distributions and >= 0.25 (Action) on shifted ones."""
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, 2000)
    cur_same = rng.normal(0.0, 1.0, 2000)
    cur_shift = rng.normal(2.0, 1.0, 2000)

    psi_same = compute_psi(ref, cur_same)
    psi_shift = compute_psi(ref, cur_shift)

    assert psi_same < 0.10
    assert classify_drift(psi_same) == "Stable"
    assert psi_shift >= 0.25
    assert classify_drift(psi_shift) == "Action"


def test_csi_table_orders_drifted_features_first() -> None:
    """Verify CSI table ranks drifted features above stable ones."""
    rng = np.random.default_rng(7)
    ref_df = pd.DataFrame({
        "STABLE_COL": rng.normal(0.0, 1.0, 500),
        "DRIFTED_COL": rng.normal(0.0, 1.0, 500),
    })
    cur_df = pd.DataFrame({
        "STABLE_COL": rng.normal(0.0, 1.0, 500),
        "DRIFTED_COL": rng.normal(3.0, 1.0, 500),
    })
    csi_df = compute_csi_table(ref_df, cur_df)
    assert csi_df.iloc[0]["feature"] == "DRIFTED_COL"
    assert csi_df.iloc[0]["status"] == "Action"
    assert csi_df.iloc[1]["status"] == "Stable"


def test_fairness_air_flags_disparate_impact() -> None:
    """Verify AIR < 0.80 is flagged when a protected group has low approval rate."""
    n = 500
    audit_df = pd.DataFrame({
        "CODE_GENDER": ["F"] * 250 + ["M"] * 250,
        "NAME_FAMILY_STATUS": ["Married"] * n,
        "CNT_CHILDREN": [0] * n,
        "AGE_YEARS": [40.0] * n,
    })
    # Group F approved 90%, Group M approved 50% -> AIR(M) = 0.50 / 0.90 = 0.5556 < 0.80
    probs = np.array([0.05] * 225 + [0.50] * 25 + [0.05] * 125 + [0.50] * 125)
    air_df = compute_fairness_air(probs, audit_df, approval_cutoff_pd=0.15, min_group_size=100)

    gender_rows = air_df[air_df["attribute"] == "CODE_GENDER"].set_index("group")
    assert bool(gender_rows.loc["F", "passes_min_air"]) is True
    assert bool(gender_rows.loc["M", "passes_min_air"]) is False
    assert gender_rows.loc["M", "AIR"] < 0.80
