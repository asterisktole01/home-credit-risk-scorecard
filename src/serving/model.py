"""MLflow pyfunc serving wrapper and champion export for Home Credit Scorecard."""

import json
import shutil
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data.bronze import load_config
from src.data.load_data import load_dev
from src.models.scorecard import build_scorecard_pipeline


class HomeCreditPyfunc(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc: Gold features -> calibrated PD -> score -> tier -> reasons."""

    def __init__(
        self,
        pipeline: Pipeline,
        feature_version: str,
        cutoff_1: float,
        cutoff_2: float,
        config_path: Path | str = "conf/config.yaml",
    ) -> None:
        self.pipeline = pipeline
        self.feature_version = feature_version
        self.cutoff_1 = cutoff_1
        self.cutoff_2 = cutoff_2
        self.config_path = Path(config_path).as_posix()

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Score applicants and return PD, credit score, risk tier, action, and reasons."""
        from src.models.explain import explain_scorecard_reasons
        from src.models.scorecard import pd_to_score

        c1 = float(params.get("cutoff_1", self.cutoff_1)) if params else self.cutoff_1
        c2 = float(params.get("cutoff_2", self.cutoff_2)) if params else self.cutoff_2

        cfg_path = Path(self.config_path.replace("\\", "/"))
        probs = self.pipeline.predict_proba(model_input)[:, 1]
        scores = pd_to_score(probs, config_path=cfg_path)
        reasons = explain_scorecard_reasons(self.pipeline, model_input, config_path=cfg_path)
        # Decision status
        tiers = np.where(probs < c1, "Low", np.where(probs < c2, "Medium", "High"))
        actions = np.where(
            probs < c1, "Auto-approve", np.where(probs < c2, "Refer", "Decline")
        )

        # history status
        has_bu = model_input["HAS_BUREAU_HISTORY"].fillna(0).astype(int)
        has_in = model_input["HAS_INTERNAL_HISTORY"].fillna(0).astype(int)
        hist_status = np.where(
            (has_bu == 1) & (has_in == 1),
            "Full history",
            np.where((has_bu == 1) | (has_in == 1), "Partial history", "No history"),
        )

        return pd.DataFrame({
            "calibrated_pd": np.round(probs, 6),
            "credit_score": scores,
            "risk_tier": tiers,
            "action": actions,
            "history_status": hist_status,
            "top_reasons": ["; ".join(r) for r in reasons],
        })


def export_champion_model(
    config_path: Path = Path("conf/config.yaml"),
    cutoff_1: float = 0.1544,
    cutoff_2: float = 0.1544,
) -> Path:
    """Fit WoE Scorecard on Dev and export HomeCreditPyfunc to models/champion/."""
    cfg = load_config(config_path)
    champ_dir = Path(cfg["paths"]["models_dir"]) / "champion"
    manifest = json.loads((Path(cfg["paths"]["gold_dir"]) / "MANIFEST.json").read_text())

    x_dev, y_dev, _ = load_dev(config_path)
    pipe = build_scorecard_pipeline(config_path).fit(x_dev, y_dev)
    pyfunc_model = HomeCreditPyfunc(
        pipeline=pipe,
        feature_version=str(manifest["feature_version"]),
        cutoff_1=cutoff_1,
        cutoff_2=cutoff_2,
        config_path=config_path,
    )

    if champ_dir.exists():
        shutil.rmtree(champ_dir)
    mlflow.pyfunc.save_model(path=str(champ_dir), python_model=pyfunc_model)
    (champ_dir / "metadata.json").write_text(
        json.dumps(
            {
                "feature_version": manifest["feature_version"],
                "cutoff_1": cutoff_1,
                "cutoff_2": cutoff_2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return champ_dir


if __name__ == "__main__":
    out_dir = export_champion_model()
    print(f"Exported champion pyfunc model to {out_dir}")
