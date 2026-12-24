"""Business-facing shipment expenditure review."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_pipeline import (
    SHIPMENT_KEY,
    TARGET,
    WEIGHT,
)

from src.inference import SCENARIOS

from src.risk import (
    build_decision_frame,
    score_shipments,
)


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_PATH = (
    ROOT / "reports" / "risk_reference.csv"
)


def nonnegative_number(value, label):

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {label}.") from None

    if not np.isfinite(number) or number < 0:
        raise ValueError(
            f"{label} must be finite and nonnegative."
        )

    return number


def load_risk_reference(
    scenario,
    path=REFERENCE_PATH,
):

    if scenario not in SCENARIOS:
        raise ValueError("Unknown evaluation scenario.")

    df = pd.read_csv(path)

    selected = df.loc[
        df["Scenario"].eq(scenario)
    ]

    if selected.empty:
        raise ValueError("Risk reference unavailable.")

    reference = {}

    for col in ("cost", "efficiency", "deviation"):

        values = selected[col].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Invalid risk reference.")

        if (values < 0).any():
            raise ValueError("Negative reference values.")

        reference[col] = values

    return reference


def review_expenditure(
    shipment_id,
    estimated_cost,
    actual_freight,
    actual_insurance,
    weight_kg,
    reference,
):

    shipment_id = str(shipment_id).strip()

    if not shipment_id:
        raise ValueError("Shipment ID is required.")

    estimate = nonnegative_number(
        estimated_cost, "estimated cost"
    )

    freight = nonnegative_number(
        actual_freight, "freight cost"
    )

    insurance = nonnegative_number(
        actual_insurance, "insurance cost"
    )

    weight = nonnegative_number(
        weight_kg, "shipment weight"
    )

    if weight <= 0:
        raise ValueError("Shipment weight must be positive.")

    actual = freight + insurance

    if not np.isfinite(actual):
        raise ValueError("Invalid total expenditure.")

    frame = pd.DataFrame([{
        SHIPMENT_KEY: shipment_id,
        TARGET: actual,
        WEIGHT: weight,
    }])

    decision = build_decision_frame(
        frame, [estimate]
    )

    scored = score_shipments(
        decision, reference
    )

    row = scored.iloc[0]

    variance = float(row["Residual"])

    variance_pct = (
        100 * variance / estimate
        if estimate > 0
        else None
    )

    category = str(row["Risk Category"])

    if category in ("High", "Critical"):
        recommendation = (
            "Prioritize detailed expenditure review."
        )
    elif variance > 0:
        recommendation = (
            "Review and document the positive cost variance."
        )
    else:
        recommendation = (
            "Continue routine financial controls."
        )

    return {
        "shipment_id": shipment_id,
        "estimated_cost": estimate,
        "actual_freight": freight,
        "actual_insurance": insurance,
        "actual_cost": actual,
        "variance": variance,
        "variance_pct": variance_pct,
        "positive_deviation": float(
            row["Positive Deviation"]
        ),
        "actual_cost_per_kg": float(
            row["Cost per Kg"]
        ),
        "cost_percentile": float(
            row["Cost Percentile"]
        ),
        "efficiency_percentile": float(
            row["Efficiency Percentile"]
        ),
        "deviation_percentile": float(
            row["Deviation Percentile"]
        ),
        "risk_score": float(row["Risk Score"]),
        "risk_category": category,
        "review_priority": bool(
            row["Review Priority"]
        ),
        "dual_high_exposure": bool(
            row["Dual High Exposure"]
        ),
        "recommendation": recommendation,
        "disclaimer": (
            "Cost deviations are investigation indicators, "
            "not confirmed overcharges or realized savings."
        ),
    }
