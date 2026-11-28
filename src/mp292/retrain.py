"""Stage 4 retraining: train v2 on train + first 70% of later.csv.

Workflow
--------
1. Load and clean train.csv (same cleaning as Stage 2).
2. Load later.csv; sort by date; split 70/30.
3. Train v2 (same Extra Trees config as the champion) on train + first 70%.
4. Evaluate v1 and v2 on the last 30%.
5. Apply promotion rule: promote v2 if MAE improves by >= 5%.
6. Register v2 in MLflow; if promoted, set it as @champion.
7. Return a results dict for findings.yaml.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from .config import ROOT, load_config
from .data_loader import load_csv, training_data_sha256
from .preprocessing import build_preprocessor, clean_data, prepare_features

_PROMOTION_THRESHOLD = 0.05  # v2 must beat v1 by at least 5%


def _load_later_split(later_path: str, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (first_70_pct, last_30_pct) of later.csv sorted by date."""
    later_raw = load_csv(later_path)
    later_sorted = later_raw.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * 0.70)
    return later_sorted.iloc[:split_idx].copy(), later_sorted.iloc[split_idx:].copy()


def retrain(config_path: str | Path | None = None) -> dict:
    cfg = load_config(config_path)
    target = cfg["data"]["target"]

    # ----- build training set: train + first 70 % of later -----
    train_raw = load_csv(cfg["data"]["train_path"])
    train_clean = clean_data(train_raw, cfg).dropna(subset=[target])

    later_70, later_30 = _load_later_split(cfg["data"]["later_path"], target)

    combined = pd.concat([train_clean, later_70], ignore_index=True)
    X_combined = prepare_features(combined, cfg)
    y_combined = combined[target]

    # ----- hold-out check set (last 30 % of later) -----
    X_check = prepare_features(later_30, cfg)
    y_check = later_30[target]

    # ----- v1 baseline on the check set -----
    v1_path = ROOT / cfg["model_output"]
    v1_model = joblib.load(v1_path)
    v1_preds = pd.Series(v1_model.predict(
        X_check.reindex(columns=v1_model.feature_names_in_, fill_value=float("nan"))
    ), index=X_check.index)
    mae_v1 = float(mean_absolute_error(y_check, v1_preds))

    # ----- train v2 (Extra Trees, same hyper-params as champion) -----
    et_params = cfg["models"]["extra_trees"]
    v2_estimator = ExtraTreesRegressor(
        n_estimators=et_params["n_estimators"],
        max_depth=et_params.get("max_depth"),
        min_samples_leaf=et_params["min_samples_leaf"],
        random_state=cfg["seed"],
        n_jobs=1,
    )
    v2_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_combined)),
        ("regressor", v2_estimator),
    ])
    v2_pipeline.fit(X_combined, y_combined)

    # Align check columns to v2's fitted features
    X_check_v2 = X_check.reindex(columns=v2_pipeline.feature_names_in_, fill_value=float("nan"))
    mae_v2 = float(mean_absolute_error(y_check, v2_pipeline.predict(X_check_v2)))

    # ----- promotion rule: v2 must be >= 5 % better -----
    improvement = (mae_v1 - mae_v2) / mae_v1
    promote = improvement >= _PROMOTION_THRESHOLD
    decision = "promote" if promote else "keep"

    # ----- log v2 run to MLflow -----
    data_hash = training_data_sha256(cfg["data"]["train_path"])
    mlflow.set_tracking_uri(cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["experiment_name"])

    with mlflow.start_run(run_name="extra_trees_v2_retrain") as run:
        mlflow.log_param("model_name", "extra_trees_v2")
        mlflow.log_param("data_sha256", data_hash)
        mlflow.log_param("retrain_later_pct", 0.70)
        mlflow.log_param("decision", decision)
        mlflow.log_metrics({
            "mae": mae_v2,
            "mae_v1_on_check": mae_v1,
            "mae_v2_on_check": mae_v2,
            "mae_later": mae_v2,
        })
        mlflow.sklearn.log_model(v2_pipeline, artifact_path="model")
        v2_run_id = run.info.run_id

    # ----- register v2 -----
    model_name = cfg["registered_model_name"]
    model_uri = f"runs:/{v2_run_id}/model"
    registered_v2 = mlflow.register_model(model_uri, model_name)
    version_v2 = str(registered_v2.version)

    from mlflow.tracking import MlflowClient
    client = MlflowClient()

    if promote:
        client.set_registered_model_alias(model_name, "champion", version_v2)
        # Save v2 to disk so the service picks it up
        joblib.dump(v2_pipeline, v1_path)

    return {
        "mae_v1_on_check": round(mae_v1, 6),
        "mae_v2_on_check": round(mae_v2, 6),
        "improvement_pct": round(improvement * 100, 2),
        "decision": decision,
        "v2_run_id": v2_run_id,
        "v2_version": version_v2,
        "promoted": promote,
    }


if __name__ == "__main__":
    print(json.dumps(retrain(), indent=2))
