import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    SHIPMENT_KEY,
    TARGET,
    WEIGHT,
)

from src.risk import (
    empirical_percentile,
    classify_risk,
    build_decision_frame,
    build_reference,
    score_shipments,
    summarize_risk,
)


@pytest.fixture
def frame():

    df = pd.DataFrame({
        SHIPMENT_KEY: ["A", "B", "C", "D"],
        TARGET: [100., 200., 300., 400.],
        WEIGHT: [10., 10., 10., 10.],
    })

    return build_decision_frame(
        df,
        [120., 200., 250., 300.],
    )


def test_percentile_bounds():

    result = empirical_percentile(
        [-1, 0, 2, 5],
        [0, 1, 2, 3, 4],
    )

    assert (result >= 0).all()
    assert (result <= 1).all()

    assert result[0] == 0
    assert result[-1] == 1


def test_percentile_ties():

    result = empirical_percentile(
        [0, 1, 2],
        [0, 0, 1, 2],
    )

    assert np.allclose(
        result,
        [0.25, 0.625, 0.875],
    )


def test_residual_identity(frame):

    assert np.allclose(
        frame["Residual"],
        [-20, 0, 50, 100],
    )


def test_positive_deviation(frame):

    assert np.allclose(
        frame["Positive Deviation"],
        [0, 0, 50, 100],
    )


def test_cost_per_kg(frame):

    assert np.allclose(
        frame["Cost per Kg"],
        [10, 20, 30, 40],
    )


def test_zero_deviation_percentile(frame):

    scored = score_shipments(
        frame,
        build_reference(frame),
    )

    zero = scored[
        scored["Positive Deviation"].eq(0)
    ]

    assert zero[
        "Deviation Percentile"
    ].eq(0).all()


def test_risk_score_bounds(frame):

    scored = score_shipments(
        frame,
        build_reference(frame),
    )

    assert scored[
        "Risk Score"
    ].between(0, 1).all()


def test_classification_boundaries():

    result = classify_risk(
        [0, 0.49, 0.50, 0.75, 0.90, 1.0]
    )

    assert result.tolist() == [
        "Low",
        "Low",
        "Medium",
        "High",
        "Critical",
        "Critical",
    ]


def test_invalid_weights(frame):

    with pytest.raises(
        ValueError,
        match="Invalid risk weights",
    ):

        score_shipments(
            frame,
            build_reference(frame),
            weights=(0.4, 0.4, 0.4),
        )


def test_priority_rank(frame):

    scored = score_shipments(
        frame,
        build_reference(frame),
    )

    assert scored[
        "Priority Rank"
    ].tolist() == [1, 2, 3, 4]

    assert scored[
        "Risk Score"
    ].is_monotonic_decreasing


def test_summary_reconciliation(frame):

    scored = score_shipments(
        frame,
        build_reference(frame),
    )

    summary = summarize_risk(scored)

    assert (
        summary["Critical"]
        + summary["High"]
        + summary["Medium"]
        + summary["Low"]
    ) == summary["Shipments"]

    assert summary[
        "High and Critical"
    ] == (
        summary["High"]
        + summary["Critical"]
    )

    assert summary[
        "Medium or Above"
    ] == (
        summary["High and Critical"]
        + summary["Medium"]
    )

    assert summary[
        "Positive Deviation"
    ] == pytest.approx(150)

    assert summary[
        "Net Deviation"
    ] == pytest.approx(130)

    assert summary[
        "Net Deviation"
    ] == pytest.approx(
        summary["Positive Deviation"]
        - summary["Negative Deviation Magnitude"]
    )


def test_zero_weight_rejected():

    df = pd.DataFrame({
        SHIPMENT_KEY: ["A"],
        TARGET: [100.],
        WEIGHT: [0.],
    })

    with pytest.raises(
        ValueError,
        match="Non-positive shipment weight",
    ):

        build_decision_frame(
            df, [90.]
        )
