"""Target-independent shipment cost inference."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)
from src.models import predict_cost
from src.data_pipeline import WEIGHT


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "artifacts" / "models"

SCENARIOS = (
    "random",
    "purchase_order_grouped",
    "project_grouped",
    "temporal",
)


def load_model_bundle(scenario, model_dir=MODEL_DIR):
    """Load an existing trusted local model artifact."""

    if scenario not in SCENARIOS:
        raise ValueError("Unknown evaluation scenario.")

    path = Path(model_dir) / f"{scenario}.joblib"

    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact unavailable: {path}"
        )

    bundle = joblib.load(path)

    required = {
        "model", "name", "factor",
        "features", "scenario",
    }

    if not required.issubset(bundle):
        raise ValueError("Incomplete model bundle.")

    if bundle["scenario"] != scenario:
        raise ValueError("Model scenario mismatch.")

    if list(bundle["features"]) != list(FEATURES):
        raise ValueError("Model feature schema mismatch.")

    factor = float(bundle["factor"])

    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid calibration factor.")

    return bundle


def prepare_inference_features(shipments):
    """Prepare shipment inputs without requiring actual cost."""

    if isinstance(shipments, dict):
        df = pd.DataFrame([shipments])
    else:
        df = shipments.copy()

    if df.empty:
        raise ValueError("No shipment inputs provided.")

    if "Scheduled Date Earliest" not in df:
        raise ValueError("Scheduled date is required.")

    dates = pd.to_datetime(
        df["Scheduled Date Earliest"],
        errors="coerce",
    )

    if dates.isna().any():
        raise ValueError("Invalid scheduled date.")

    df["Scheduled Year"] = dates.dt.year
    df["Scheduled Month"] = dates.dt.month
    df["Scheduled Quarter"] = dates.dt.quarter

    missing = set(FEATURES).difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing shipment features: {sorted(missing)}"
        )

    X = df[FEATURES].copy()

    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        )

    if not np.isfinite(
        X[NUMERIC_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid numerical inputs.")

    if (X[NUMERIC_FEATURES] < 0).any().any():
        raise ValueError("Negative numerical inputs.")

    if X[WEIGHT].le(0).any():
        raise ValueError("Shipment weight must be positive.")

    count_columns = [
        "Total Pack Quantity",
        "Line Item Count",
        "Unique Products",
        "Manufacturing Site Count",
        "Sub Classification Count",
    ]

    for col in count_columns:
        values = X[col].to_numpy(dtype=float)

        if (values < 1).any():
            raise ValueError(f"{col} must be positive.")

        if not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{col} must be an integer.")

    for col in [
        "Unique Products",
        "Manufacturing Site Count",
        "Sub Classification Count",
    ]:
        if X[col].gt(X["Line Item Count"]).any():
            raise ValueError(
                f"{col} cannot exceed line item count."
            )

    for col in CATEGORICAL_FEATURES:
        X[col] = (
            X[col]
            .astype("string")
            .fillna("Unknown")
            .str.strip()
            .replace("", "Unknown")
            .astype(str)
        )

    return X


def estimate_shipments(bundle, shipments):
    """Generate nonnegative logistics cost estimates."""

    X = prepare_inference_features(shipments)

    if list(X.columns) != list(bundle["features"]):
        raise ValueError("Inference feature mismatch.")

    predictions = predict_cost(
        bundle["model"],
        bundle["name"],
        X,
        factor=bundle["factor"],
    )

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite cost estimate.")

    if (predictions < 0).any():
        raise ValueError("Negative cost estimate.")

    return predictions
