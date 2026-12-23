"""Validation-only feature availability sensitivity analysis."""

from pathlib import Path

import pandas as pd

from src.data_pipeline import (
    load_raw_data,
    build_shipments,
    WEIGHT,
)

from src.features import prepare_features
from src.splits import build_splits

from src.models import (
    make_model,
    fit_model,
    predict_cost,
)

from src.metrics import regression_metrics


ROOT = Path(__file__).resolve().parents[1]


def main():

    _, df = build_shipments(load_raw_data())

    X, y = prepare_features(df)

    configurations = {
        "Full Features": X.columns.tolist(),

        "Without Weight": [
            col for col in X.columns
            if col != WEIGHT
        ],
    }

    results = []

    for scenario, split in build_splits(df).items():

        train, validation, _ = split

        print(f"\n===== {scenario.upper()} =====")

        for model_name in [
            "XGBoost Direct",
            "XGBoost Log",
        ]:

            for configuration, columns in (
                configurations.items()
            ):

                model = make_model(
                    model_name,
                    columns,
                )

                fit_model(
                    model,
                    model_name,
                    X.iloc[train][columns],
                    y.iloc[train],
                )

                prediction = predict_cost(
                    model,
                    model_name,
                    X.iloc[validation][columns],
                )

                scores = regression_metrics(
                    y.iloc[validation],
                    prediction,
                )

                results.append({
                    "Scenario": scenario,
                    "Model": model_name,
                    "Configuration": configuration,
                    "Features": len(columns),
                    **scores,
                })

                print(
                    f"{model_name:18s}"
                    f" {configuration:16s}"
                    f" MAE=${scores['MAE']:,.2f}"
                    f" R2={scores['R2']:.4f}"
                    f" WAPE={scores['WAPE']:.2f}%"
                    f" Bias=${scores['Bias']:,.2f}"
                )

    results = pd.DataFrame(results)

    report_dir = ROOT / "reports"

    report_dir.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(
        report_dir / "feature_sensitivity.csv",
        index=False,
    )

    comparison = results.pivot(
        index=["Scenario", "Model"],
        columns="Configuration",
        values="MAE",
    )

    comparison["MAE Increase (%)"] = (
        100 * (
            comparison["Without Weight"]
            / comparison["Full Features"]
            - 1
        )
    )

    print("\n===== WEIGHT SENSITIVITY =====")

    print(
        comparison.round(2).to_string()
    )

    print("\nSENSITIVITY ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
