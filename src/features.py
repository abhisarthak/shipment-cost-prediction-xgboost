"""Shipment-level feature construction and leakage prevention."""

import numpy as np
import pandas as pd

from src.data_pipeline import TARGET, WEIGHT


NUMERIC_FEATURES = [
    WEIGHT,
    "Shipment Value (USD)",
    "Total Pack Quantity",
    "Line Item Count",
    "Unique Products",
    "Manufacturing Site Count",
    "Sub Classification Count",
    "Scheduled Year",
    "Scheduled Month",
    "Scheduled Quarter",
    "Scheduled Date Spread",
]

CATEGORICAL_FEATURES = [
    "Country",
    "Managed By",
    "Fulfill Via",
    "Vendor INCO Term",
    "Shipment Mode",
    "Vendor",
    "Product Group",
    "Manufacturing Site",
    "Sub Classification",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FORBIDDEN_FEATURES = {
    "ID",
    "ASN/DN #",
    "Project Code",
    "PQ #",
    "PO / SO #",
    "Freight Cost (USD)",
    "Line Item Insurance (USD)",
    "Total Logistics Cost (USD)",
    "Logistics Cost per Kg",
    "Delivered to Client Date",
    "Delivery Recorded Date",
    "Eligible",
    "Exclusion Reason",
    "Insurance Complete",
    "Insurance Count",
    "Freight Count",
    "Weight Count",
}


def prepare_features(shipments):
    """Create an explicit, leakage-controlled feature matrix."""

    df = shipments.copy()

    dates = pd.to_datetime(
        df["Scheduled Date Earliest"],
        errors="coerce",
    )

    df["Scheduled Year"] = dates.dt.year
    df["Scheduled Month"] = dates.dt.month
    df["Scheduled Quarter"] = dates.dt.quarter

    missing = set(FEATURES).difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    leaked = set(FEATURES).intersection(
        FORBIDDEN_FEATURES
    )

    if leaked:
        raise ValueError(
            f"Forbidden features detected: {sorted(leaked)}"
        )

    X = df[FEATURES].copy()

    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(
            X[col], errors="coerce"
        )

    X[NUMERIC_FEATURES] = (
        X[NUMERIC_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
    )

    for col in CATEGORICAL_FEATURES:
        X[col] = (
            X[col]
            .astype("string")
            .fillna("Unknown")
            .astype(str)
        )

    y = pd.to_numeric(
        df[TARGET], errors="coerce"
    )

    if not np.isfinite(y).all():
        raise ValueError("Invalid target values.")

    if y.lt(0).any():
        raise ValueError("Negative target values.")

    return X, y


if __name__ == "__main__":

    from src.data_pipeline import (
        load_raw_data,
        build_shipments,
    )

    _, shipments = build_shipments(
        load_raw_data()
    )

    X, y = prepare_features(shipments)

    print("\n===== FEATURE ENGINEERING =====")

    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)
    print("Numerical features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))

    print("\nFeature names:")
    print(X.columns.tolist())

    print("\nMissing values:")
    print(X.isna().sum().to_string())

    print("\nCategorical cardinality:")
    print(
        X[CATEGORICAL_FEATURES]
        .nunique()
        .to_string()
    )

    print("\nForbidden feature intersection:")
    print(set(X.columns) & FORBIDDEN_FEATURES)

    print("\nTarget summary:")
    print(y.describe().to_string())

    print("\nFEATURE ENGINEERING COMPLETED")
