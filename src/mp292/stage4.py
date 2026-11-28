"""Stage 4 entry point: run all monitoring, retraining, and holdout prediction.

Usage (from repo root):
    PYTHONPATH=src python3 -m mp292.stage4

What it does:
1. PSI for every numeric column (train vs later).
2. v1 MAE per village_cluster on later.csv.
3. Retrain v2 on train + first 70% of later; compare on last 30%; decide.
4. Predict holdout_features.csv with @champion; save predictions/holdout_predictions.csv.
5. Fill in monitoring and tracking sections of findings.yaml.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import yaml

from .config import ROOT, load_config
from .data_loader import load_csv
from .holdout import predict_holdout
from .monitor import compute_mae_by_group, compute_psi
from .preprocessing import clean_data
from .retrain import retrain


def run_stage4(config_path: str | Path | None = None) -> dict:
    cfg = load_config(config_path)
    target = cfg["data"]["target"]

    # ----- load and clean train -----
    train_raw = load_csv(cfg["data"]["train_path"])
    train_clean = clean_data(train_raw, cfg)

    # ----- load later -----
    later_raw = load_csv(cfg["data"]["later_path"])

    # --- 1. PSI ---
    psi_scores = compute_psi(train_clean, later_raw)
    most_drifted = max(psi_scores, key=lambda k: psi_scores[k])

    # --- 2. MAE by group (v1 on full later.csv) ---
    v1_model = joblib.load(ROOT / cfg["model_output"])
    later_with_target = later_raw.dropna(subset=[target])
    mae_by_group = compute_mae_by_group(v1_model, later_with_target, target)
    worst_group = max(mae_by_group, key=lambda k: mae_by_group[k])

    # --- 3. Retrain v2 ---
    retrain_result = retrain(config_path)

    # --- 4. Holdout predictions ---
    predict_holdout(config_path)

    # --- 5. Update findings.yaml ---
    findings_path = ROOT / "findings.yaml"
    with findings_path.open(encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    # tracking section — values confirmed from STAGE2_COMPLETION_REPORT.md
    findings["tracking"] = {
        "experiment_name": cfg["experiment_name"],
        "best_run_id": "c39c96b36a7a46f6bece2e1afb37717f",
        "registered_model_name": cfg["registered_model_name"],
        "champion_version": 2 if retrain_result["promoted"] else 1,
    }

    findings["monitoring"] = {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": retrain_result["mae_v1_on_check"],
        "mae_v2_on_check": retrain_result["mae_v2_on_check"],
        "decision": retrain_result["decision"],
    }

    with findings_path.open("w", encoding="utf-8") as f:
        yaml.dump(findings, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    summary = {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "retrain": retrain_result,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_stage4()
