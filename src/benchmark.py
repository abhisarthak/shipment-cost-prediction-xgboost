"""Reproducible shipment cost model benchmarking."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from src.data_pipeline import (
    load_raw_data,
    build_shipments,
    SHIPMENT_KEY,
    WEIGHT,
)

from src.features import prepare_features
from src.splits import build_splits, validate_split

from src.models import (
    MODEL_NAMES,
    make_model,
    fit_model,
    predict_cost,
    smearing_factor,
)

from src.metrics import regression_metrics


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "artifacts" / "models"


def calibration_split(df, train, scenario):

    subset = df.iloc[train].reset_index(
        drop=True
    )

    from sklearn.model_selection import (
        train_test_split,
        GroupShuffleSplit,
    )

    relative = np.arange(len(subset))

    if scenario == "temporal":

        dates = pd.to_datetime(
            subset["Scheduled Date Earliest"]
        )

        latest = pd.to_datetime(
            subset["Scheduled Date Latest"]
        )

        cutoff = dates.sort_values().iloc[
            int(0.8 * len(subset))
        ]

        fit_idx = np.flatnonzero(
            (dates < cutoff)
            & (latest < cutoff)
        )

        cal_idx = np.flatnonzero(
            dates >= cutoff
        )

    elif scenario in [
        "purchase_order_grouped",
        "project_grouped",
    ]:

        group_col = (
            "PO / SO #"
            if scenario == "purchase_order_grouped"
            else "Project Code"
        )

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=42,
        )

        fit_idx, cal_idx = next(
            splitter.split(
                relative,
                groups=subset[group_col],
            )
        )

    else:

        fit_idx, cal_idx = train_test_split(
            relative,
            test_size=0.20,
            random_state=42,
        )

    if not len(fit_idx) or not len(cal_idx):
        raise ValueError(
            "Empty calibration partition."
        )

    return train[fit_idx], train[cal_idx]


def run_benchmark():

    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    _, df = build_shipments(
        load_raw_data()
    )

    X, y = prepare_features(df)

    validation_results = []
    test_results = []
    prediction_frames = []
    split_frames = []

    splits = build_splits(df)

    for scenario, split in splits.items():

        validate_split(df, split)

        train, validation, test = split

        print(
            f"\n===== {scenario.upper()} =====",
            flush=True,
        )

        print(
            "Train:", len(train),
            "Validation:", len(validation),
            "Test:", len(test),
            flush=True,
        )

        for label, idx in [
            ("train", train),
            ("validation", validation),
            ("test", test),
        ]:

            split_frames.append(
                pd.DataFrame({
                    "Scenario": scenario,
                    SHIPMENT_KEY:
                        df.iloc[idx][SHIPMENT_KEY]
                        .to_numpy(),
                    "Partition": label,
                })
            )

        candidates = {}

        for name in MODEL_NAMES:

            started = time.perf_counter()

            model = make_model(
                name, X.columns.tolist()
            )

            factor = 1.0

            if name == "XGBoost Calibrated Log":

                fit_idx, cal_idx = calibration_split(
                    df, train, scenario
                )

                fit_model(
                    model,
                    name,
                    X.iloc[fit_idx],
                    y.iloc[fit_idx],
                )

                factor = smearing_factor(
                    model,
                    X.iloc[cal_idx],
                    y.iloc[cal_idx],
                )

                fitted_count = len(fit_idx)

            else:

                fit_model(
                    model,
                    name,
                    X.iloc[train],
                    y.iloc[train],
                )

                fitted_count = len(train)

            prediction = predict_cost(
                model,
                name,
                X.iloc[validation],
                factor,
            )

            scores = regression_metrics(
                y.iloc[validation],
                prediction,
            )

            elapsed = (
                time.perf_counter() - started
            )

            validation_results.append({
                "Scenario": scenario,
                "Model": name,
                "Training Records": fitted_count,
                "Validation Records": len(validation),
                "Smearing Factor": factor,
                "Seconds": elapsed,
                **scores,
            })

            candidates[name] = (
                model,
                factor,
                scores,
            )

            print(
                f"{name:26s}"
                f" MAE=${scores['MAE']:,.2f}"
                f" RMSE=${scores['RMSE']:,.2f}"
                f" R2={scores['R2']:.4f}"
                f" WAPE={scores['WAPE']:.2f}%"
                f" Bias=${scores['Bias']:,.2f}"
                f" Time={elapsed:.1f}s",
                flush=True,
            )

        winner = min(
            candidates,
            key=lambda name:
                candidates[name][2]["MAE"],
        )

        model, factor, _ = candidates[winner]

        prediction = predict_cost(
            model,
            winner,
            X.iloc[test],
            factor,
        )

        scores = regression_metrics(
            y.iloc[test],
            prediction,
        )

        baseline, baseline_factor, _ = (
            candidates["Median Baseline"]
        )

        baseline_prediction = predict_cost(
            baseline,
            "Median Baseline",
            X.iloc[test],
            baseline_factor,
        )

        baseline_scores = regression_metrics(
            y.iloc[test],
            baseline_prediction,
        )

        improvement = 100 * (
            1 - scores["MAE"]
            / baseline_scores["MAE"]
        )

        test_results.append({
            "Scenario": scenario,
            "Selected Model": winner,
            "Test Records": len(test),
            "Baseline MAE": baseline_scores["MAE"],
            "MAE Improvement (%)": improvement,
            "Smearing Factor": factor,
            **scores,
        })

        frame = df.iloc[test].copy()

        frame["Scenario"] = scenario
        frame["Selected Model"] = winner
        frame["Actual Cost"] = y.iloc[test].to_numpy()
        frame["Predicted Cost"] = prediction

        frame["Residual"] = (
            frame["Actual Cost"]
            - frame["Predicted Cost"]
        )

        frame["Positive Deviation"] = (
            frame["Residual"].clip(lower=0)
        )

        frame["Absolute Error"] = (
            frame["Residual"].abs()
        )

        prediction_frames.append(frame)

        joblib.dump(
            {
                "model": model,
                "name": winner,
                "factor": factor,
                "features": X.columns.tolist(),
                "scenario": scenario,
            },
            MODEL_DIR / f"{scenario}.joblib",
        )

        print(
            "\nSelected model:", winner,
            flush=True,
        )

        print(
            f"Test MAE: ${scores['MAE']:,.2f}",
            flush=True,
        )

        print(
            f"Test R2: {scores['R2']:.4f}",
            flush=True,
        )

        print(
            f"MAE improvement: {improvement:.2f}%",
            flush=True,
        )

        pd.DataFrame(
            validation_results
        ).to_csv(
            REPORT_DIR / "validation_results.csv",
            index=False,
        )

        pd.DataFrame(
            test_results
        ).to_csv(
            REPORT_DIR / "test_results.csv",
            index=False,
        )

        pd.concat(
            prediction_frames,
            ignore_index=True,
        ).to_csv(
            REPORT_DIR / "test_predictions.csv",
            index=False,
        )

        pd.concat(
            split_frames,
            ignore_index=True,
        ).to_csv(
            REPORT_DIR / "split_manifest.csv",
            index=False,
        )

    print("\n===== FINAL TEST RESULTS =====")

    print(
        pd.DataFrame(test_results)
        .round(4)
        .to_string(index=False)
    )

    print("\nBENCHMARK COMPLETED")


if __name__ == "__main__":
    run_benchmark()
