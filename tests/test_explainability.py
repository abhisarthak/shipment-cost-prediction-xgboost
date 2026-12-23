import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    load_raw_data,
    build_shipments,
)

from src.features import prepare_features

from src.models import (
    make_model,
    fit_model,
    predict_cost,
)

from src.explainability import explain_model


@pytest.fixture(scope="module")
def dataset():

    _, df = build_shipments(
        load_raw_data()
    )

    return prepare_features(df)


@pytest.mark.parametrize(
    "name",
    ["XGBoost Direct", "XGBoost Log"],
)
def test_shap_reconstruction(dataset, name):

    X, y = dataset

    model = make_model(name)

    model.set_params(
        model__n_estimators=30
    )

    fit_model(
        model,
        name,
        X.iloc[:500],
        y.iloc[:500],
    )

    bundle = {
        "model": model,
        "name": name,
        "factor": 1.0,
        "features": X.columns.tolist(),
    }

    subset = X.iloc[500:550]

    result = explain_model(
        bundle, subset
    )

    assert result["grouped"].shape == (
        50, 20
    )

    assert np.isfinite(
        result["grouped"].to_numpy()
    ).all()

    np.testing.assert_allclose(
        result["reconstructed_cost"],
        predict_cost(
            model, name, subset
        ),
        rtol=1e-4,
        atol=0.01,
    )

    expected_space = (
        "log1p(USD)"
        if name == "XGBoost Log"
        else "USD"
    )

    assert (
        result["output_space"]
        == expected_space
    )


def test_explanation_report_integrity():

    global_report = pd.read_csv(
        "reports/shap_global_importance.csv"
    )

    local_report = pd.read_csv(
        "reports/shap_local_explanations.csv"
    )

    assert len(global_report) == 80

    assert len(local_report) == 4497

    assert not local_report.duplicated(
        ["Scenario", "ASN/DN #"]
    ).any()

    totals = global_report.groupby(
        "Scenario"
    )["Importance Share (%)"].sum()

    np.testing.assert_allclose(
        totals.to_numpy(),
        100.0,
        atol=1e-6,
    )


def test_explanation_risk_reconciliation():

    local = pd.read_csv(
        "reports/shap_local_explanations.csv"
    )

    risk = pd.read_csv(
        "reports/shipment_risk_scores.csv"
    )

    comparison = local.merge(
        risk,
        on=["Scenario", "ASN/DN #"],
        suffixes=("_shap", "_risk"),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    assert len(comparison) == 4497

    assert comparison["_merge"].eq(
        "both"
    ).all()

    np.testing.assert_allclose(
        comparison["Predicted Cost_shap"],
        comparison["Predicted Cost_risk"],
        rtol=0,
        atol=1e-6,
    )
