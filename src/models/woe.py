"""In-fold monotonic Weight-of-Evidence (WoE) binner with explicit 'No history' bin & IV screen."""

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def calc_woe_iv(
    good_counts: np.ndarray, bad_counts: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute Laplace-smoothed WoE per bin and total Information Value (IV)."""
    dist_good = (good_counts + 0.5) / (good_counts.sum() + 0.5 * len(good_counts))
    dist_bad = (bad_counts + 0.5) / (bad_counts.sum() + 0.5 * len(bad_counts))
    woe = np.log(dist_good / dist_bad)
    iv = float(np.sum((dist_good - dist_bad) * woe))
    return woe, iv


def _bin_counts(
    x_obs: np.ndarray, y_obs: np.ndarray, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (good_counts, bad_counts) for each bin defined by edges."""
    bin_idx = np.clip(np.digitize(x_obs, edges[1:-1], right=True), 0, len(edges) - 2)
    n_bins = len(edges) - 1
    total = np.bincount(bin_idx, minlength=n_bins).astype("float64")
    bads = np.bincount(bin_idx, weights=y_obs, minlength=n_bins).astype("float64")
    return total - bads, bads


def _merge_bins_to_monotonic(
    x_obs: np.ndarray, y_obs: np.ndarray, max_bins: int, min_bin_pct: float
) -> np.ndarray:
    """Start with quantile edges, then merge small or non-monotonic adjacent bins."""
    quantiles = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
    edges = np.concatenate(([-np.inf], np.unique(np.quantile(x_obs, quantiles)), [np.inf]))

    # Determine expected trend direction (increasing vs decreasing bad rate)
    ranks = pd.Series(x_obs).rank().to_numpy()
    corr = np.corrcoef(ranks, y_obs)[0, 1] if np.std(ranks) > 0 else 0.0
    increasing = bool(corr >= 0.0)
    min_count = max(int(min_bin_pct * len(x_obs)), 30)

    while len(edges) > 2:
        goods, bads = _bin_counts(x_obs, y_obs, edges)
        counts = goods + bads

        # 1. Merge any bin smaller than min_count into its neighbor
        small_bins = np.where(counts < min_count)[0]
        if len(small_bins) > 0:
            first_small = int(small_bins[0])
            edge_to_drop = 1 if first_small == 0 else first_small
            edges = np.delete(edges, edge_to_drop)
            continue

        # 2. Merge adjacent bins that violate monotonicity
        bad_rates = bads / np.maximum(counts, 1.0)
        diffs = np.diff(bad_rates)
        violations = np.where(diffs < -1e-12 if increasing else diffs > 1e-12)[0]
        if len(violations) == 0:
            break
        edges = np.delete(edges, int(violations[0]) + 1)

    return edges


class MonotonicWoEBinner(BaseEstimator, TransformerMixin):
    """In-fold monotonic WoE binner with explicit 'No history' bin, IV & collinearity screen."""

    def __init__(
        self,
        max_bins: int = 10,
        min_bin_pct: float = 0.05,
        min_cat_pct: float = 0.01,
        min_iv: float = 0.02,
        max_corr: float = 0.70,
        max_features: int = 30,
        categorical_features: tuple[str, ...] = (
            "NAME_EDUCATION_TYPE",
            "NAME_INCOME_TYPE",
        ),
    ) -> None:
        self.max_bins = max_bins
        self.min_bin_pct = min_bin_pct
        self.min_cat_pct = min_cat_pct
        self.min_iv = min_iv
        self.max_corr = max_corr
        self.max_features = max_features
        self.categorical_features = categorical_features

    def _fit_numeric(self, s: pd.Series, y_arr: np.ndarray) -> dict[str, Any]:
        """Fit monotonic quantile bins + explicit 'Missing / No history' bin for a numeric col."""
        arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64")
        miss_mask = np.isnan(arr)
        x_obs, y_obs = arr[~miss_mask], y_arr[~miss_mask]

        if len(x_obs) == 0 or np.unique(x_obs).size <= 1:
            g = np.array([(y_arr == 0).sum()], dtype="float64")
            b = np.array([(y_arr == 1).sum()], dtype="float64")
            woe, iv = calc_woe_iv(g, b)
            return {
                "kind": "num",
                "edges": np.array([-np.inf, np.inf]),
                "woe": woe,
                "missing_woe": 0.0,
                "iv": iv,
                "labels": ["All"],
                "bin_goods": g,
                "bin_bads": b,
            }

        edges = _merge_bins_to_monotonic(x_obs, y_obs, self.max_bins, self.min_bin_pct)
        goods_obs, bads_obs = _bin_counts(x_obs, y_obs, edges)
        labels = [f"({edges[i]:.3g}, {edges[i + 1]:.3g}]" for i in range(len(edges) - 1)]

        if miss_mask.any():
            y_miss = y_arr[miss_mask]
            b_miss = float(y_miss.sum())
            g_miss = float(len(y_miss) - b_miss)
            all_g = np.append(goods_obs, g_miss)
            all_b = np.append(bads_obs, b_miss)
            all_woe, iv = calc_woe_iv(all_g, all_b)
            woe_bins, miss_woe = all_woe[:-1], float(all_woe[-1])
            labels.append("Missing / No history")
            bin_goods, bin_bads = all_g, all_b
        else:
            woe_bins, iv = calc_woe_iv(goods_obs, bads_obs)
            miss_woe = 0.0
            bin_goods, bin_bads = goods_obs, bads_obs

        return {
            "kind": "num",
            "edges": edges,
            "woe": woe_bins,
            "missing_woe": miss_woe,
            "iv": iv,
            "labels": labels,
            "bin_goods": bin_goods,
            "bin_bads": bin_bads,
        }

    def _fit_categorical(self, s: pd.Series, y_arr: np.ndarray) -> dict[str, Any]:
        """Fit WoE mapping for a categorical column with rare-level & missing grouping."""
        vals = s.astype("object").where(s.notna(), "__MISSING__").astype(str)
        freqs = vals.value_counts(normalize=True)
        keep_cats = set(freqs[freqs >= self.min_cat_pct].index) | {"__MISSING__"}
        grouped = vals.where(vals.isin(keep_cats), "__RARE__")

        agg = pd.DataFrame({"cat": grouped, "y": y_arr}).groupby("cat", observed=False)["y"].agg(
            ["count", "sum"]
        )
        bads = agg["sum"].to_numpy(dtype="float64")
        goods = agg["count"].to_numpy(dtype="float64") - bads
        woe, iv = calc_woe_iv(goods, bads)
        cat_map = {cat: float(w) for cat, w in zip(agg.index, woe, strict=True)}
        return {
            "kind": "cat",
            "keep_cats": keep_cats,
            "cat_map": cat_map,
            "default_woe": float(cat_map.get("__RARE__", 0.0)),
            "iv": iv,
            "labels": list(agg.index),
            "bin_goods": goods,
            "bin_bads": bads,
        }

    def _transform_col(self, s: pd.Series, spec: dict[str, Any]) -> np.ndarray:
        """Map a single Series to its fitted WoE values using spec."""
        if spec["kind"] == "num":
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64")
            out = np.full(len(arr), spec["missing_woe"], dtype="float64")
            obs = ~np.isnan(arr)
            if obs.any():
                edges = spec["edges"]
                idx = np.clip(np.digitize(arr[obs], edges[1:-1], right=True), 0, len(edges) - 2)
                out[obs] = spec["woe"][idx]
            return out

        vals = s.astype("object").where(s.notna(), "__MISSING__").astype(str)
        grouped = vals.where(vals.isin(spec["keep_cats"]), "__RARE__")
        return grouped.map(spec["cat_map"]).fillna(spec["default_woe"]).to_numpy(dtype="float64")

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> Self:
        """Fit WoE bins per feature, build iv_table_, and screen by IV & collinearity."""
        y_arr = np.asarray(y, dtype="float64")
        self.specs_: dict[str, dict[str, Any]] = {}
        for col in X.columns:
            is_cat = col in self.categorical_features or not pd.api.types.is_numeric_dtype(X[col])
            self.specs_[col] = (
                self._fit_categorical(X[col], y_arr)
                if is_cat
                else self._fit_numeric(X[col], y_arr)
            )

        self.iv_table_ = (
            pd.DataFrame([{"feature": c, "iv": sp["iv"]} for c, sp in self.specs_.items()])
            .sort_values("iv", ascending=False)
            .reset_index(drop=True)
        )

        candidates = self.iv_table_.loc[self.iv_table_["iv"] >= self.min_iv, "feature"].tolist()
        if not candidates:
            candidates = self.iv_table_["feature"].head(5).tolist()

        woe_cand = pd.DataFrame(
            {c: self._transform_col(X[c], self.specs_[c]) for c in candidates},
            index=X.index,
        )
        corr_mat = woe_cand.corr().abs()
        selected: list[str] = []
        for col in candidates:
            if any(corr_mat.loc[col, kept] >= self.max_corr for kept in selected):
                continue
            selected.append(col)
            if len(selected) >= self.max_features:
                break
        self.selected_features_ = selected
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform X into a DataFrame of WoE values for self.selected_features_."""
        return pd.DataFrame(
            {c: self._transform_col(X[c], self.specs_[c]) for c in self.selected_features_},
            index=X.index,
        )
