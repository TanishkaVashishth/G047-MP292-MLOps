"""Stage 4 final prediction: predict holdout_features.csv with the @champion model.

Saves predictions/holdout_predictions.csv with columns record_id,prediction.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from .config import ROOT, load_config
from .predict import predict_frame


def predict_holdout(config_path: str | Path | None = None) -> Path:
    cfg = load_config(config_path)
    holdout_path = ROOT / cfg["data"]["holdout_path"]
    if not holdout_path.exists():
        raise FileNotFoundError(
            f"Holdout file not found: {holdout_path}. "
            "Place data/raw/holdout_features.csv in the repository root before running."
        )

    holdout = pd.read_csv(holdout_path)
    model = joblib.load(ROOT / cfg["model_output"])
    preds = predict_frame(model, holdout)

    output_dir = ROOT / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "holdout_predictions.csv"

    result = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": preds.values,
    })
    result.to_csv(output_path, index=False)
    print(f"Saved {len(result)} predictions to {output_path}")
    return output_path


if __name__ == "__main__":
    path = predict_holdout()
    print(json.dumps({"output": str(path)}, indent=2))
