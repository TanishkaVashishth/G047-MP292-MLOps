# MP292 Stage 4 Completion Report

**Contributor:** Atharv Kundu (S24CSEU0016)

## Scope

Stage 4 covers drift monitoring, v2 retraining, the promotion decision, holdout
prediction, and completing `findings.yaml`. The original CSV files remain
unmodified and are not committed; `mlflow.db` is updated with the v2 run.

## New modules

| File | Purpose |
|---|---|
| `src/mp292/monitor.py` | PSI per numeric column; MAE per village_cluster group |
| `src/mp292/retrain.py` | Train v2 on train + first 70% of later; compare on last 30%; register in MLflow |
| `src/mp292/holdout.py` | Predict `holdout_features.csv` with @champion; write `predictions/holdout_predictions.csv` |
| `src/mp292/stage4.py` | Orchestrator: runs all of the above and fills `findings.yaml` |

## Running Stage 4

From the repository root with the three CSV files in place:

```bash
# macOS / Linux
PYTHONPATH=src python3 -m mp292.stage4

# Windows PowerShell
$env:PYTHONPATH = "src"
py -3.12 -m mp292.stage4
```

## PSI methodology

Equal-width bins (10) anchored to the training distribution. Epsilon = 1e-4
prevents log(0) on empty bins. Columns monitored: `cows`, `buffaloes`,
`fodder_price_rs`, `temp_c`, `vet_visits`, `feed_kg`.

## Retraining methodology

- v2 uses the same Extra Trees configuration as the Stage 2 champion
  (n_estimators=300, min_samples_leaf=2, random_state=42).
- Training set: cleaned `train.csv` + first 70% of `later.csv` (sorted by date).
- Check set: last 30% of `later.csv`.
- Promotion rule: v2 is promoted only if its MAE on the check set is at least 5%
  lower than v1's MAE on the same rows.

## Holdout predictions

`predictions/holdout_predictions.csv` has two columns (`record_id`, `prediction`),
one row per record in `holdout_features.csv`, produced by the @champion model.

## findings.yaml

The `tracking` and `monitoring` sections are filled in by `stage4.py` after
running. All numeric values come from running code on the actual data files.
