"""Stage 4 monitoring: PSI per numeric column and MAE per village_cluster group.

Population Stability Index (PSI) formula (10 equal-width bins on the training
distribution, as in P13):
  PSI = sum((actual% - expected%) * ln(actual% / expected%))

A tiny epsilon avoids log(0); empty bins get epsilon rather than 0.
"""
import numpy as np
import pandas as pd

EPSILON = 1e-4
N_BINS = 10

NUMERIC_COLS = ["cows", "buffaloes", "fodder_price_rs", "temp_c", "vet_visits", "feed_kg"]


def _psi_one_column(train_vals: pd.Series, later_vals: pd.Series, n_bins: int = N_BINS) -> float:
    """PSI for one numeric column using equal-width bins anchored to the training range."""
    train_clean = train_vals.dropna()
    later_clean = later_vals.dropna()
    if len(train_clean) == 0 or len(later_clean) == 0:
        return 0.0

    min_val = train_clean.min()
    max_val = train_clean.max()
    if min_val == max_val:
        return 0.0

    bins = np.linspace(min_val, max_val, n_bins + 1)
    bins[0] -= 1e-9   # include the minimum value in the first bin
    bins[-1] += 1e-9  # include the maximum value in the last bin

    expected_counts, _ = np.histogram(train_clean, bins=bins)
    actual_counts, _ = np.histogram(later_clean, bins=bins)

    expected_pct = expected_counts / len(train_clean)
    actual_pct = actual_counts / len(later_clean)

    # Replace zero bins with epsilon so ln is defined
    expected_pct = np.where(expected_pct == 0, EPSILON, expected_pct)
    actual_pct = np.where(actual_pct == 0, EPSILON, actual_pct)

    psi = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
    return round(psi, 6)


def compute_psi(train_df: pd.DataFrame, later_df: pd.DataFrame) -> dict[str, float]:
    """Return PSI for every numeric monitoring column."""
    return {col: _psi_one_column(train_df[col], later_df[col])
            for col in NUMERIC_COLS if col in train_df.columns and col in later_df.columns}


def compute_mae_by_group(model, later_df: pd.DataFrame, target: str, group_col: str = "village_cluster") -> dict[str, float]:
    """Return v1's MAE on later.csv split by village_cluster."""
    from .predict import predict_frame
    from sklearn.metrics import mean_absolute_error

    results = {}
    for group, subset in later_df.groupby(group_col):
        y_true = subset[target]
        preds = predict_frame(model, subset.drop(columns=[target]))
        results[str(group)] = round(float(mean_absolute_error(y_true, preds)), 6)
    return results
