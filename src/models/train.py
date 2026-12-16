"""5-fold Dev CV training for WoE Scorecard and LightGBM Challenger with MLflow logging."""

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.bronze import load_config
from src.data.load_data import load_dev
from src.models.challenger import fit_calibrated_lgbm
from src.models.evaluate import (
    compute_credit_metrics,
    compute_reliability_curve,
    select_champion,
)
from src.models.scorecard import build_scorecard_pipeline, extract_points_table


def _save_reliability_plot(rel_df: pd.DataFrame, model_name: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(
        rel_df["mean_predicted_pd"],
        rel_df["observed_default_rate"],
        marker="o",
        label=model_name,
    )
    ax.plot([0, 0.45], [0, 0.45], "k--", alpha=0.5, label="Perfect")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(0, 0.45)
    ax.set_title(f"Dev OOF Reliability Curve — {model_name}")
    ax.set_xlabel("Mean Predicted PD")
    ax.set_ylabel("Observed Default Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_training(
    config_path: Path = Path("conf/config.yaml"),
    n_splits: int = 5,
) -> tuple[pd.DataFrame, str, str]:
    """Run 5-fold Dev CV for both models, log to local MLflow, and return comparison."""
    cfg = load_config(config_path)
    seed = int(cfg["split"]["seed"])
    gold_manifest = json.loads((Path(cfg["paths"]["gold_dir"]) / "MANIFEST.json").read_text())

    x_dev, y_dev, _ = load_dev(config_path)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_woe = np.zeros(len(x_dev), dtype="float64")
    oof_lgbm = np.zeros(len(x_dev), dtype="float64")

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(x_dev, y_dev), start=1):
        x_tr, y_tr = x_dev.iloc[tr_idx], y_dev.iloc[tr_idx]
        x_val = x_dev.iloc[val_idx]

        sc_pipe = build_scorecard_pipeline(config_path).fit(x_tr, y_tr)
        oof_woe[val_idx] = sc_pipe.predict_proba(x_val)[:, 1]

        cal_lgbm = fit_calibrated_lgbm(x_tr, y_tr, config_path=config_path, seed_offset=fold_idx)
        oof_lgbm[val_idx] = cal_lgbm.predict_proba(x_val)[:, 1]

    y_arr = y_dev.to_numpy()
    comparison_df = pd.DataFrame(
        {
            "WoE_Scorecard": compute_credit_metrics(y_arr, oof_woe),
            "Calibrated_LightGBM": compute_credit_metrics(y_arr, oof_lgbm),
        }
    ).T
    champion, rationale = select_champion(comparison_df)

    full_sc = build_scorecard_pipeline(config_path).fit(x_dev, y_dev)
    full_lgbm = fit_calibrated_lgbm(x_dev, y_dev, config_path=config_path)

    mlflow.set_tracking_uri(str(cfg["paths"]["mlflow_tracking_uri"]))
    mlflow.set_experiment("home_credit_risk")

    oofs = {"WoE_Scorecard": oof_woe, "Calibrated_LightGBM": oof_lgbm}
    for name, preds in oofs.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags(
                {
                    "feature_version": gold_manifest["feature_version"],
                    "split_manifest_sha256": gold_manifest["split_manifest_sha256"],
                    "recommended_champion": str(name == champion),
                }
            )
            for k, v in comparison_df.loc[name].items():
                mlflow.log_metric(f"dev_oof_{k.lower()}", float(v))

            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                rel_df = compute_reliability_curve(y_arr, preds)
                rel_plot = tmp_dir / f"reliability_{name}.png"
                _save_reliability_plot(rel_df, name, rel_plot)
                mlflow.log_artifact(str(rel_plot))

                if name == "WoE_Scorecard":
                    iv_csv = tmp_dir / "iv_table.csv"
                    pts_csv = tmp_dir / "scorecard_points.csv"
                    full_sc.named_steps["woe"].iv_table_.to_csv(iv_csv, index=False)
                    extract_points_table(full_sc, config_path).to_csv(pts_csv, index=False)
                    mlflow.log_artifact(str(iv_csv))
                    mlflow.log_artifact(str(pts_csv))
                    mlflow.sklearn.log_model(
                        full_sc, name="model", serialization_format="cloudpickle"
                    )
                else:
                    mlflow.sklearn.log_model(
                        full_lgbm, name="model", serialization_format="cloudpickle"
                    )

    return comparison_df, champion, rationale


if __name__ == "__main__":
    comp, champ, why = run_training()
    print(comp)
    print(f"\nChampion: {champ}\nRationale: {why}")
