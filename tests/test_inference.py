import numpy as np
import pandas as pd
import pytest

from src.features import FEATURES
from src.data_pipeline import TARGET, WEIGHT, FREIGHT, INSURANCE

from src.inference import (
    SCENARIOS,
    load_model_bundle,
    prepare_inference_features,
    estimate_shipments,
)


@pytest.fixture(scope="module")
def shipments():
    return pd.read_csv(
        "reports/test_predictions.csv"
    )


def planning_inputs(row):

    derived = {
        "Scheduled Year",
        "Scheduled Month",
        "Scheduled Quarter",
    }

    columns = [
        col for col in FEATURES
        if col not in derived
    ] + ["Scheduled Date Earliest"]

    return row[columns].to_dict()


def test_target_independent_features(shipments):

    inputs = planning_inputs(shipments.iloc[0])

    assert TARGET not in inputs
    assert FREIGHT not in inputs
    assert INSURANCE not in inputs

    X = prepare_inference_features(inputs)

    assert list(X.columns) == list(FEATURES)
    assert X.shape == (1, len(FEATURES))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_historical_prediction_reconciliation(
    shipments, scenario
):

    bundle = load_model_bundle(scenario)

    sample = shipments.loc[
        shipments["Scenario"].eq(scenario)
    ].head(5)

    inputs = pd.DataFrame([
        planning_inputs(row)
        for _, row in sample.iterrows()
    ])

    estimates = estimate_shipments(bundle, inputs)

    np.testing.assert_allclose(
        estimates,
        sample["Predicted Cost"].to_numpy(),
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "weight", [0, -1, np.nan, np.inf]
)
def test_invalid_weight(shipments, weight):

    inputs = planning_inputs(shipments.iloc[0])
    inputs[WEIGHT] = weight

    with pytest.raises(ValueError):
        prepare_inference_features(inputs)


def test_missing_feature(shipments):

    inputs = planning_inputs(shipments.iloc[0])
    del inputs["Country"]

    with pytest.raises(ValueError):
        prepare_inference_features(inputs)


def test_invalid_date(shipments):

    inputs = planning_inputs(shipments.iloc[0])
    inputs["Scheduled Date Earliest"] = "invalid"

    with pytest.raises(ValueError):
        prepare_inference_features(inputs)


def test_inconsistent_counts(shipments):

    inputs = planning_inputs(shipments.iloc[0])

    inputs["Line Item Count"] = 1
    inputs["Unique Products"] = 2

    with pytest.raises(ValueError):
        prepare_inference_features(inputs)


def test_unknown_scenario():

    with pytest.raises(ValueError):
        load_model_bundle("unknown")
