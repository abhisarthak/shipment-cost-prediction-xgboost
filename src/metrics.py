"""Regression metrics for monetary cost prediction."""

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def regression_metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction shape mismatch.")

    if not np.isfinite(y_true).all():
        raise ValueError("Invalid actual values.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Invalid predictions.")

    errors = y_pred - y_true

    denominator = np.abs(y_true).sum()

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "R2": float(
            r2_score(y_true, y_pred)
        ),

        "WAPE": float(
            100 * np.abs(errors).sum() / denominator
        ) if denominator > 0 else np.nan,

        "Bias": float(errors.mean()),

        "Actual Total": float(y_true.sum()),

        "Predicted Total": float(y_pred.sum()),

        "Aggregate Error (%)": float(
            100 * errors.sum() / denominator
        ) if denominator > 0 else np.nan,
    }
