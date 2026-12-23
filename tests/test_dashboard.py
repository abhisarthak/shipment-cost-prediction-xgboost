from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"

PAGES = [
    "Executive Overview",
    "Model Evaluation",
    "Risk Intelligence",
    "Shipment Investigation",
    "SHAP Explainability",
    "Sensitivity & Methodology",
]

SCENARIOS = [
    "Random holdout",
    "Purchase order grouped",
    "Project grouped",
    "Temporal holdout",
]


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dashboard_page(page, scenario):

    app = AppTest.from_file(
        str(APP),
        default_timeout=60,
    ).run()

    assert not app.exception
    assert not app.error

    app.sidebar.selectbox[0].set_value(scenario)
    app.sidebar.radio[0].set_value(page)

    app.run()

    assert not app.exception
    assert not app.error
    assert len(app.header) > 0


def test_risk_empty_filter():

    app = AppTest.from_file(
        str(APP),
        default_timeout=60,
    ).run()

    app.sidebar.radio[0].set_value(
        "Risk Intelligence"
    ).run()

    assert not app.exception

    app.multiselect[0].set_value([]).run()

    assert not app.exception

    assert any(
        "No shipments match" in item.value
        for item in app.warning
    )


def test_shipment_selection():

    app = AppTest.from_file(
        str(APP),
        default_timeout=60,
    ).run()

    app.sidebar.radio[0].set_value(
        "Shipment Investigation"
    ).run()

    assert not app.exception
    assert not app.error

    shipment = app.selectbox[1]

    shipment.set_value(
        shipment.options[-1]
    ).run()

    assert not app.exception
    assert not app.error
