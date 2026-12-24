import numpy as np
import pandas as pd
import pytest

from src.business_review import (
    load_risk_reference,
    review_expenditure,
)

from src.data_pipeline import WEIGHT, FREIGHT, INSURANCE


@pytest.fixture(scope="module")
def reference():
    return load_risk_reference("temporal")


def review(reference, **overrides):

    inputs = {
        "shipment_id": "TEST-001",
        "estimated_cost": 10000,
        "actual_freight": 13500,
        "actual_insurance": 500,
        "weight_kg": 1000,
        "reference": reference,
    }

    inputs.update(overrides)

    return review_expenditure(**inputs)


def test_financial_identity(reference):

    result = review(reference)

    assert result["actual_cost"] == 14000
    assert result["variance"] == 4000
    assert result["variance_pct"] == 40
    assert result["positive_deviation"] == 4000
    assert result["actual_cost_per_kg"] == 14


def test_negative_variance(reference):

    result = review(
        reference,
        actual_freight=7500,
    )

    assert result["actual_cost"] == 8000
    assert result["variance"] == -2000
    assert result["variance_pct"] == -20
    assert result["positive_deviation"] == 0


def test_zero_variance(reference):

    result = review(
        reference,
        actual_freight=9500,
    )

    assert result["variance"] == 0
    assert result["positive_deviation"] == 0


def test_zero_estimate(reference):

    result = review(
        reference,
        estimated_cost=0,
    )

    assert result["variance_pct"] is None
    assert result["variance"] == 14000


def test_risk_bounds(reference):

    result = review(reference)

    assert 0 <= result["risk_score"] <= 1

    assert result["risk_category"] in {
        "Low", "Medium", "High", "Critical"
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("estimated_cost", -1),
        ("actual_freight", -1),
        ("actual_insurance", -1),
        ("weight_kg", 0),
        ("weight_kg", -1),
        ("actual_freight", np.nan),
        ("actual_insurance", np.inf),
        ("shipment_id", ""),
    ],
)
def test_invalid_inputs(reference, field, value):

    with pytest.raises(ValueError):
        review(reference, **{field: value})


def test_historical_review_reconciliation(reference):

    scores = pd.read_csv(
        "reports/shipment_risk_scores.csv"
    )

    row = scores.loc[
        scores["Scenario"].eq("temporal")
        & scores["ASN/DN #"].eq("DN-3489")
    ].iloc[0]

    result = review_expenditure(
        shipment_id=row["ASN/DN #"],
        estimated_cost=row["Predicted Cost"],
        actual_freight=row[FREIGHT],
        actual_insurance=row[INSURANCE],
        weight_kg=row[WEIGHT],
        reference=reference,
    )

    assert result["risk_category"] == row["Risk Category"]

    np.testing.assert_allclose(
        result["risk_score"],
        row["Risk Score"],
        rtol=0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        result["variance"],
        row["Residual"],
        rtol=0,
        atol=1e-6,
    )


def test_no_misleading_global_rank(reference):

    result = review(reference)

    assert "priority_rank" not in result


def test_business_disclaimer(reference):

    result = review(reference)

    assert "not confirmed overcharges" in result["disclaimer"]
