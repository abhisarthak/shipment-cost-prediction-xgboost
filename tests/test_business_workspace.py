"""End-to-end tests for the business workspace."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"


def open_workspace():

    app = AppTest.from_file(
        str(APP),
        default_timeout=60,
    ).run()

    app.sidebar.radio[0].set_value(
        "Shipment Cost Workspace"
    ).run()

    assert not app.exception
    assert not app.error

    return app


def click_button(app, label):

    button = next(
        b for b in app.button
        if b.label == label
    )

    button.click().run()

    assert not app.exception
    assert not app.error


def confirm_historical(app):

    app.selectbox(
        key="business_template"
    ).set_value("DN-3489").run()

    click_button(
        app,
        "Generate and confirm estimate",
    )


def test_workspace_loads():

    app = open_workspace()

    assert any(
        h.value == "Shipment Cost Workspace"
        for h in app.header
    )


def test_historical_estimate():

    app = open_workspace()

    confirm_historical(app)

    confirmed = app.session_state[
        "business_confirmed_estimate"
    ]

    assert confirmed["shipment_id"] == "DN-3489"

    assert confirmed["estimate"] == pytest.approx(
        14588.126483194506,
        abs=1e-6,
    )


def test_historical_expenditure_review():

    app = open_workspace()

    confirm_historical(app)

    click_button(
        app,
        "Compare expenditure and assess risk",
    )

    result = app.session_state[
        "business_completed_review"
    ]

    assert result["actual_cost"] == pytest.approx(
        49230.61
    )

    assert result["variance"] == pytest.approx(
        34642.48351680549
    )

    assert result["risk_score"] == pytest.approx(
        0.963819095477387
    )

    assert result["risk_category"] == "Critical"


def test_confirmed_estimate_stability():

    app = open_workspace()

    confirm_historical(app)

    before = app.session_state[
        "business_confirmed_estimate"
    ]["estimate"]

    click_button(
        app,
        "Compare expenditure and assess risk",
    )

    after = app.session_state[
        "business_confirmed_estimate"
    ]["estimate"]

    assert before == after


def test_workspace_reset():

    app = open_workspace()

    confirm_historical(app)

    click_button(
        app,
        "Compare expenditure and assess risk",
    )

    click_button(
        app,
        "Start a new shipment review",
    )

    assert (
        "business_confirmed_estimate"
        not in app.session_state
    )

    assert (
        "business_completed_review"
        not in app.session_state
    )


def test_custom_shipment_workflow():

    app = open_workspace()

    app.radio(
        key="business_mode"
    ).set_value("Custom shipment").run()

    app.selectbox(
        key="business_template"
    ).set_value("DN-3489").run()

    weight = next(
        n for n in app.number_input
        if n.label == "Shipment weight (kg)"
    )

    weight.set_value(1200.0)

    value = next(
        n for n in app.number_input
        if n.label ==
        "Shipment commercial value (USD)"
    )

    value.set_value(35000.0)

    click_button(
        app,
        "Generate and confirm estimate",
    )

    confirmed = app.session_state[
        "business_confirmed_estimate"
    ]

    assert confirmed["mode"] == "Custom shipment"
    assert confirmed["estimate"] >= 0

    assert (
        confirmed["inputs"]["Weight (Kilograms)"]
        == 1200.0
    )

    app.number_input(
        key="business_actual_freight"
    ).set_value(20000.0)

    app.number_input(
        key="business_actual_insurance"
    ).set_value(150.0)

    click_button(
        app,
        "Compare expenditure and assess risk",
    )

    result = app.session_state[
        "business_completed_review"
    ]

    assert result["actual_cost"] == 20150.0

    assert result["variance"] == pytest.approx(
        20150.0 - confirmed["estimate"]
    )

    assert 0 <= result["risk_score"] <= 1
