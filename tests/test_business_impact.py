from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.business_impact import calculate_impact


ROOT = Path(__file__).resolve().parents[1]


def impact(**overrides):

    inputs = {
        "total_shipments": 1199,
        "priority_shipments": 157,
        "total_positive_deviation": 3348047.603195,
        "priority_positive_deviation": 2336765.702256,
        "review_minutes": 30,
        "hourly_cost": 25,
        "recovery_pct": 1,
    }

    inputs.update(overrides)

    return calculate_impact(**inputs)


def test_workload_reduction():

    result = impact()

    assert result["avoided_reviews"] == 1042

    assert result["workload_reduction_pct"] == (
        pytest.approx(100 * 1042 / 1199)
    )


def test_labor_capacity():

    result = impact()

    assert result["released_hours"] == 521
    assert result["labor_capacity_value"] == 13025

    assert result["conventional_hours"] == (
        result["prioritized_hours"]
        + result["released_hours"]
    )


def test_recovery_scenario():

    result = impact()

    assert result["hypothetical_recovery"] == (
        pytest.approx(23367.65702256)
    )


def test_zero_recovery():

    assert impact(
        recovery_pct=0
    )["hypothetical_recovery"] == 0


def test_zero_deviations():

    result = impact(
        total_positive_deviation=0,
        priority_positive_deviation=0,
    )

    assert result["deviation_capture_pct"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("total_shipments", 0),
        ("priority_shipments", 1200),
        ("review_minutes", -1),
        ("hourly_cost", -1),
        ("recovery_pct", 101),
        ("recovery_pct", float("nan")),
        ("priority_positive_deviation", 4000000),
        ("priority_shipments", 1.5),
    ],
)
def test_invalid_assumptions(field, value):

    with pytest.raises(ValueError):
        impact(**{field: value})


@pytest.mark.parametrize(
    "scenario",
    [
        "Random holdout",
        "Purchase order grouped",
        "Project grouped",
        "Temporal holdout",
    ],
)
def test_impact_dashboard(scenario):

    app = AppTest.from_file(
        str(ROOT / "dashboard" / "app.py"),
        default_timeout=60,
    ).run()

    app.sidebar.selectbox[0].set_value(
        scenario
    ).run()

    app.sidebar.radio[0].set_value(
        "Business Impact Simulator"
    ).run()

    assert not app.exception
    assert not app.error

    assert any(
        h.value == "Business Impact Simulator"
        for h in app.header
    )
