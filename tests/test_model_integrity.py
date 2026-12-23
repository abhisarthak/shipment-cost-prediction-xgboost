import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    load_raw_data,
    build_shipments,
)

from src.features import (
    prepare_features,
    FORBIDDEN_FEATURES,
)

from src.splits import (
    build_splits,
    validate_split,
)

from src.metrics import regression_metrics

from src.models import (
    make_model,
    fit_model,
    predict_cost,
)

from src.benchmark import calibration_split


@pytest.fixture(scope="module")
def dataset():

    _, df = build_shipments(
        load_raw_data()
    )

    X, y = prepare_features(df)

    return df, X, y, build_splits(df)


def test_feature_dimensions(dataset):

    _, X, y, _ = dataset

    assert X.shape == (5991, 20)
    assert y.shape == (5991,)


def test_no_forbidden_features(dataset):

    _, X, _, _ = dataset

    assert not (
        set(X.columns)
        & FORBIDDEN_FEATURES
    )


def test_no_missing_features(dataset):

    _, X, _, _ = dataset

    assert not X.isna().any().any()


def test_all_splits_disjoint(dataset):

    df, _, _, splits = dataset

    for split in splits.values():

        covered = validate_split(df, split)

        assert covered == len(df)


@pytest.mark.parametrize(
    "scenario,column",
    [
        (
            "purchase_order_grouped",
            "PO / SO #",
        ),
        (
            "project_grouped",
            "Project Code",
        ),
    ],
)
def test_group_isolation(
    dataset, scenario, column
):

    df, _, _, splits = dataset

    partitions = [
        set(df.iloc[idx][column])
        for idx in splits[scenario]
    ]

    assert not partitions[0] & partitions[1]
    assert not partitions[0] & partitions[2]
    assert not partitions[1] & partitions[2]


def test_temporal_order(dataset):

    df, _, _, splits = dataset

    train, validation, test = splits["temporal"]

    earliest = pd.to_datetime(
        df["Scheduled Date Earliest"]
    )

    latest = pd.to_datetime(
        df["Scheduled Date Latest"]
    )

    assert latest.iloc[train].max() < (
        earliest.iloc[validation].min()
    )

    assert latest.iloc[validation].max() < (
        earliest.iloc[test].min()
    )


def test_calibration_isolation(dataset):

    df, _, _, splits = dataset

    for scenario, split in splits.items():

        train, validation, test = split

        fit, calibration = calibration_split(
            df, train, scenario
        )

        assert not set(fit) & set(calibration)

        assert set(fit).issubset(set(train))

        assert set(calibration).issubset(
            set(train)
        )

        assert not set(calibration) & set(test)

        assert not (
            set(calibration) & set(validation)
        )


def test_perfect_prediction_metrics():

    actual = np.array([100., 200., 300.])

    result = regression_metrics(
        actual, actual
    )

    assert result["MAE"] == 0
    assert result["RMSE"] == 0
    assert result["R2"] == 1
    assert result["WAPE"] == 0
    assert result["Bias"] == 0


def test_metric_calculation():

    result = regression_metrics(
        [100, 200],
        [120, 180],
    )

    assert result["MAE"] == 20

    assert result["RMSE"] == 20

    assert result["WAPE"] == pytest.approx(
        13.333333333
    )

    assert result["Bias"] == 0


def test_baseline_predictions(dataset):

    _, X, y, splits = dataset

    train, _, test = splits["random"]

    model = make_model(
        "Median Baseline"
    )

    fit_model(
        model,
        "Median Baseline",
        X.iloc[train],
        y.iloc[train],
    )

    prediction = predict_cost(
        model,
        "Median Baseline",
        X.iloc[test],
    )

    assert np.isfinite(prediction).all()

    assert (prediction >= 0).all()

    assert np.allclose(
        prediction,
        np.median(y.iloc[train]),
    )
