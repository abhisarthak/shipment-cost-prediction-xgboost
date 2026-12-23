"""Reference-based retrospective shipment risk intelligence."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import (
    load_raw_data,
    build_shipments,
    SHIPMENT_KEY,
    TARGET,
    WEIGHT,
)

from src.features import prepare_features
from src.splits import build_splits
from src.models import predict_cost


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "artifacts" / "models"

DEFAULT_WEIGHTS = (0.30, 0.30, 0.40)


def empirical_percentile(values, reference):

    values = np.asarray(values, dtype=float)

    reference = np.sort(
        np.asarray(reference, dtype=float)
    )

    if not len(reference):
        raise ValueError("Empty reference population.")

    if not np.isfinite(reference).all():
        raise ValueError("Invalid reference values.")

    if not np.isfinite(values).all():
        raise ValueError("Invalid scoring values.")

    left = np.searchsorted(
        reference, values, side="left"
    )

    right = np.searchsorted(
        reference, values, side="right"
    )

    return (left + right) / (
        2.0 * len(reference)
    )


def build_decision_frame(df, predictions):

    result = df.copy().reset_index(drop=True)

    predictions = np.asarray(
        predictions, dtype=float
    )

    if len(predictions) != len(result):
        raise ValueError("Prediction length mismatch.")

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid predictions.")

    if (predictions < 0).any():
        raise ValueError("Negative predictions.")

    if result[WEIGHT].le(0).any():
        raise ValueError("Non-positive shipment weight.")

    result["Actual Cost"] = result[TARGET]

    result["Predicted Cost"] = predictions

    result["Residual"] = (
        result["Actual Cost"]
        - result["Predicted Cost"]
    )

    result["Positive Deviation"] = (
        result["Residual"].clip(lower=0)
    )

    result["Absolute Error"] = (
        result["Residual"].abs()
    )

    result["Cost per Kg"] = (
        result["Actual Cost"]
        / result[WEIGHT]
    )

    return result


def build_reference(frame):

    return {
        "cost": frame["Actual Cost"].to_numpy(),
        "efficiency": frame["Cost per Kg"].to_numpy(),
        "deviation": frame[
            "Positive Deviation"
        ].to_numpy(),
    }


def classify_risk(scores):

    scores = np.asarray(scores, dtype=float)

    return np.select(
        [
            scores >= 0.90,
            scores >= 0.75,
            scores >= 0.50,
        ],
        [
            "Critical",
            "High",
            "Medium",
        ],
        default="Low",
    )


def score_shipments(
    frame,
    reference,
    weights=DEFAULT_WEIGHTS,
):

    weights = np.asarray(weights, dtype=float)

    if (
        weights.shape != (3,)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.isclose(weights.sum(), 1.0)
    ):
        raise ValueError("Invalid risk weights.")

    result = frame.copy()

    result["Cost Percentile"] = (
        empirical_percentile(
            result["Actual Cost"],
            reference["cost"],
        )
    )

    result["Efficiency Percentile"] = (
        empirical_percentile(
            result["Cost per Kg"],
            reference["efficiency"],
        )
    )

    deviation_percentile = empirical_percentile(
        result["Positive Deviation"],
        reference["deviation"],
    )

    result["Deviation Percentile"] = np.where(
        result["Positive Deviation"] > 0,
        deviation_percentile,
        0.0,
    )

    result["Risk Score"] = (
        weights[0] * result["Cost Percentile"]
        + weights[1] * result["Efficiency Percentile"]
        + weights[2] * result["Deviation Percentile"]
    )

    result["Risk Category"] = classify_risk(
        result["Risk Score"]
    )

    cost_threshold = float(
        np.quantile(reference["cost"], 0.90)
    )

    efficiency_threshold = float(
        np.quantile(reference["efficiency"], 0.90)
    )

    result["Dual High Exposure"] = (
        result["Actual Cost"].ge(cost_threshold)
        & result["Cost per Kg"].ge(
            efficiency_threshold
        )
    )

    result["Review Priority"] = (
        result["Risk Category"]
        .isin(["High", "Critical"])
    )

    result["Cost P90 Threshold"] = cost_threshold

    result["Efficiency P90 Threshold"] = (
        efficiency_threshold
    )

    result = result.sort_values(
        [
            "Risk Score",
            "Positive Deviation",
            SHIPMENT_KEY,
        ],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    result["Priority Rank"] = np.arange(
        1, len(result) + 1
    )

    return result


def summarize_risk(frame):

    counts = frame[
        "Risk Category"
    ].value_counts()

    priority = frame[
        frame["Review Priority"]
    ]

    dual = frame[
        frame["Dual High Exposure"]
    ]

    return {
        "Shipments": len(frame),

        "Actual Total":
            frame["Actual Cost"].sum(),

        "Predicted Total":
            frame["Predicted Cost"].sum(),

        "Net Deviation":
            frame["Residual"].sum(),

        "Positive Deviation":
            frame["Positive Deviation"].sum(),

        "Negative Deviation Magnitude":
            -frame["Residual"].clip(upper=0).sum(),

        "Positive Deviation Shipments":
            int(
                frame["Positive Deviation"]
                .gt(0).sum()
            ),

        "Critical": int(counts.get("Critical", 0)),
        "High": int(counts.get("High", 0)),
        "Medium": int(counts.get("Medium", 0)),
        "Low": int(counts.get("Low", 0)),

        "High and Critical": len(priority),

        "Medium or Above":
            int(
                frame["Risk Category"]
                .ne("Low").sum()
            ),

        "Priority Positive Deviation":
            priority["Positive Deviation"].sum(),

        "Dual High Exposure": len(dual),

        "Dual Exposure Positive Deviation":
            dual["Positive Deviation"].sum(),

        "Cost P90 Threshold":
            frame["Cost P90 Threshold"].iloc[0],

        "Efficiency P90 Threshold":
            frame["Efficiency P90 Threshold"].iloc[0],
    }


def main():

    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    _, df = build_shipments(
        load_raw_data()
    )

    X, _ = prepare_features(df)

    summaries = []
    decision_frames = []
    reference_frames = []
    sensitivity_results = []

    for scenario, split in build_splits(df).items():

        _, validation, test = split

        bundle = joblib.load(
            MODEL_DIR / f"{scenario}.joblib"
        )

        model = bundle["model"]
        name = bundle["name"]
        factor = bundle["factor"]
        columns = bundle["features"]

        validation_prediction = predict_cost(
            model,
            name,
            X.iloc[validation][columns],
            factor,
        )

        validation_frame = build_decision_frame(
            df.iloc[validation],
            validation_prediction,
        )

        reference = build_reference(
            validation_frame
        )

        reference_frame = pd.DataFrame(
            reference
        )

        reference_frame["Scenario"] = scenario

        reference_frames.append(
            reference_frame
        )

        test_prediction = predict_cost(
            model,
            name,
            X.iloc[test][columns],
            factor,
        )

        test_frame = build_decision_frame(
            df.iloc[test],
            test_prediction,
        )

        scored = score_shipments(
            test_frame,
            reference,
        )

        scored["Scenario"] = scenario

        scored["Selected Model"] = name

        summary = {
            "Scenario": scenario,
            "Selected Model": name,
            "Reference Records": len(validation),
            **summarize_risk(scored),
        }

        summaries.append(summary)

        decision_frames.append(scored)

        for label, weights in {
            "Default": (0.30, 0.30, 0.40),
            "Equal": (1/3, 1/3, 1/3),
            "Cost Emphasis": (0.50, 0.25, 0.25),
            "Deviation Emphasis": (0.20, 0.20, 0.60),
        }.items():

            alternative = score_shipments(
                test_frame,
                reference,
                weights,
            )

            default_ids = set(
                scored.loc[
                    scored["Review Priority"],
                    SHIPMENT_KEY,
                ]
            )

            alternative_ids = set(
                alternative.loc[
                    alternative["Review Priority"],
                    SHIPMENT_KEY,
                ]
            )

            union = default_ids | alternative_ids

            jaccard = (
                len(default_ids & alternative_ids)
                / len(union)
                if union else 1.0
            )

            sensitivity_results.append({
                "Scenario": scenario,
                "Configuration": label,
                "Cost Weight": weights[0],
                "Efficiency Weight": weights[1],
                "Deviation Weight": weights[2],
                "Priority Jaccard": jaccard,
                **summarize_risk(alternative),
            })

        print(
            f"\n===== {scenario.upper()} ====="
        )

        for key, value in summary.items():

            if isinstance(value, (float, np.floating)):
                print(f"{key}: {value:,.2f}")
            else:
                print(f"{key}: {value}")

    pd.DataFrame(summaries).to_csv(
        REPORT_DIR / "risk_summary.csv",
        index=False,
    )

    pd.concat(
        decision_frames,
        ignore_index=True,
    ).to_csv(
        REPORT_DIR / "shipment_risk_scores.csv",
        index=False,
    )

    pd.concat(
        reference_frames,
        ignore_index=True,
    ).to_csv(
        REPORT_DIR / "risk_reference.csv",
        index=False,
    )

    pd.DataFrame(
        sensitivity_results
    ).to_csv(
        REPORT_DIR / "risk_sensitivity.csv",
        index=False,
    )

    print("\n===== RISK SUMMARY =====")

    print(
        pd.DataFrame(summaries)[[
            "Scenario",
            "Shipments",
            "Positive Deviation",
            "Critical",
            "High",
            "Medium",
            "Low",
            "High and Critical",
        ]].to_string(index=False)
    )

    print("\nRISK INTELLIGENCE COMPLETED")


if __name__ == "__main__":
    main()
