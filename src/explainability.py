"""Global and local TreeSHAP explanations."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.data_pipeline import (
    load_raw_data,
    build_shipments,
    SHIPMENT_KEY,
)

from src.features import (
    prepare_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

from src.splits import build_splits

from src.models import (
    predict_cost,
    is_log_model,
)


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "artifacts" / "models"


def explain_model(bundle, X):

    pipeline = bundle["model"]

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    estimator = pipeline.named_steps["model"]

    transformed = preprocessor.transform(X)

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    matrix = xgb.DMatrix(transformed)

    booster = estimator.get_booster()

    contributions = booster.predict(
        matrix,
        pred_contribs=True,
    ).astype(np.float64)

    raw_predictions = booster.predict(
        matrix,
        output_margin=True,
    ).astype(np.float64)

    reconstructed = contributions.sum(axis=1)

    # Native TreeSHAP uses finite-precision arithmetic.
    # Direct and log models require different tolerances.
    log_output = is_log_model(bundle["name"])

    raw_atol = 1e-4 if log_output else 0.05
    raw_rtol = 1e-5

    np.testing.assert_allclose(
        reconstructed,
        raw_predictions,
        rtol=raw_rtol,
        atol=raw_atol,
    )

    base_values = contributions[:, -1]

    shap_values = contributions[:, :-1]

    grouped = pd.DataFrame(
        0.0,
        index=np.arange(len(X)),
        columns=bundle["features"],
    )

    for j, name in enumerate(feature_names):

        if name.startswith("numeric__"):

            original = name.removeprefix(
                "numeric__"
            )

        elif name.startswith("categorical__"):

            encoded = name.removeprefix(
                "categorical__"
            )

            matches = [
                col
                for col in CATEGORICAL_FEATURES
                if encoded.startswith(col + "_")
            ]

            if not matches:
                raise ValueError(
                    f"Unmapped feature: {name}"
                )

            original = max(matches, key=len)

        else:

            raise ValueError(
                f"Unexpected feature: {name}"
            )

        grouped[original] += shap_values[:, j]

    np.testing.assert_allclose(
        grouped.sum(axis=1).to_numpy()
        + base_values,
        raw_predictions,
        rtol=raw_rtol,
        atol=raw_atol,
    )

    # Verify that grouping itself introduces no
    # meaningful additional reconstruction error.
    np.testing.assert_allclose(
        grouped.sum(axis=1).to_numpy()
        + base_values,
        reconstructed,
        rtol=1e-12,
        atol=1e-8,
    )

    if is_log_model(bundle["name"]):

        reconstructed_cost = np.maximum(
            np.exp(reconstructed)
            * bundle["factor"] - 1,
            0,
        )

        output_space = "log1p(USD)"

    else:

        reconstructed_cost = np.maximum(
            reconstructed, 0
        )

        output_space = "USD"

    predicted_cost = predict_cost(
        pipeline,
        bundle["name"],
        X,
        bundle["factor"],
    )

    np.testing.assert_allclose(
        reconstructed_cost,
        predicted_cost,
        rtol=1e-4,
        atol=0.05,
    )

    return {
        "grouped": grouped,
        "base_values": base_values,
        "raw_predictions": raw_predictions,
        "predicted_cost": predicted_cost,
        "reconstructed_cost": reconstructed_cost,
        "output_space": output_space,
        "raw_error": float(
            np.max(
                np.abs(
                    reconstructed
                    - raw_predictions
                )
            )
        ),
    }


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    _, df = build_shipments(
        load_raw_data()
    )

    X, _ = prepare_features(df)

    risk = pd.read_csv(
        REPORT_DIR / "shipment_risk_scores.csv"
    )

    global_frames = []
    local_frames = []
    checks = []

    for scenario, split in build_splits(df).items():

        _, _, test = split

        bundle = joblib.load(
            MODEL_DIR / f"{scenario}.joblib"
        )

        subset = X.iloc[test][
            bundle["features"]
        ]

        result = explain_model(
            bundle, subset
        )

        grouped = result["grouped"]

        importance = pd.DataFrame({
            "Feature": grouped.columns,
            "Mean Absolute SHAP":
                grouped.abs().mean().to_numpy(),
            "Mean Signed SHAP":
                grouped.mean().to_numpy(),
        })

        importance = importance.sort_values(
            "Mean Absolute SHAP",
            ascending=False,
        ).reset_index(drop=True)

        total = importance[
            "Mean Absolute SHAP"
        ].sum()

        importance["Importance Share (%)"] = (
            100
            * importance["Mean Absolute SHAP"]
            / total
            if total > 0 else 0
        )

        importance["Rank"] = np.arange(
            1, len(importance) + 1
        )

        importance["Scenario"] = scenario

        importance["Model"] = bundle["name"]

        importance["Output Space"] = (
            result["output_space"]
        )

        global_frames.append(importance)

        local = grouped.copy()

        local[SHIPMENT_KEY] = (
            df.iloc[test][SHIPMENT_KEY]
            .to_numpy()
        )

        local["Scenario"] = scenario

        local["Model"] = bundle["name"]

        local["Output Space"] = (
            result["output_space"]
        )

        local["Base Value"] = (
            result["base_values"]
        )

        local["Raw Model Output"] = (
            result["raw_predictions"]
        )

        local["Predicted Cost"] = (
            result["predicted_cost"]
        )

        risk_subset = risk.loc[
            risk["Scenario"].eq(scenario),
            [
                SHIPMENT_KEY,
                "Actual Cost",
                "Risk Score",
                "Risk Category",
                "Priority Rank",
                "Positive Deviation",
            ],
        ]

        local = local.merge(
            risk_subset,
            on=SHIPMENT_KEY,
            how="left",
            validate="one_to_one",
        )

        assert len(local) == len(test)

        assert local["Risk Score"].notna().all()

        local_frames.append(local)

        max_cost_error = float(
            np.max(
                np.abs(
                    result["predicted_cost"]
                    - result["reconstructed_cost"]
                )
            )
        )

        checks.append({
            "Scenario": scenario,
            "Explained Shipments": len(test),
            "Output Space":
                result["output_space"],
            "Maximum Raw Additivity Error":
                result["raw_error"],
            "Maximum Cost Reconstruction Error":
                max_cost_error,
        })

        print(f"\n===== {scenario.upper()} =====")

        print("Model:", bundle["name"])

        print("Explained shipments:", len(test))

        print(
            "Output space:",
            result["output_space"],
        )

        print(
            importance[[
                "Rank",
                "Feature",
                "Mean Absolute SHAP",
                "Importance Share (%)",
            ]].head(10).round(5).to_string(
                index=False
            )
        )

        print(
            "Maximum raw additivity error:",
            result["raw_error"],
        )

        print(
            "Maximum cost reconstruction error:",
            max_cost_error,
        )

    pd.concat(
        global_frames,
        ignore_index=True,
    ).to_csv(
        REPORT_DIR / "shap_global_importance.csv",
        index=False,
    )

    pd.concat(
        local_frames,
        ignore_index=True,
    ).to_csv(
        REPORT_DIR / "shap_local_explanations.csv",
        index=False,
    )

    pd.DataFrame(checks).to_csv(
        REPORT_DIR / "shap_verification.csv",
        index=False,
    )

    print("\n===== SHAP VERIFICATION =====")

    print(
        pd.DataFrame(checks).to_string(
            index=False
        )
    )

    print("\nEXPLAINABILITY COMPLETED")


if __name__ == "__main__":
    main()
