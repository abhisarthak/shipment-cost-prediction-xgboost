import numpy as np
import pytest

from src.data_pipeline import (
    load_raw_data,
    build_shipments,
    SHIPMENT_KEY,
    FREIGHT,
    WEIGHT,
    INSURANCE,
    TARGET,
)


@pytest.fixture(scope="module")
def datasets():
    raw = load_raw_data()
    shipments, eligible = build_shipments(raw)
    return raw, shipments, eligible


def test_raw_dataset_dimensions(datasets):
    raw, _, _ = datasets
    assert raw.shape == (10324, 33)


def test_shipment_count(datasets):
    _, shipments, _ = datasets
    assert len(shipments) == 7030


def test_eligible_count(datasets):
    _, _, eligible = datasets
    assert len(eligible) == 5991


def test_unique_shipment_ids(datasets):
    _, shipments, eligible = datasets
    assert shipments[SHIPMENT_KEY].is_unique
    assert eligible[SHIPMENT_KEY].is_unique


def test_one_first_line_per_shipment(datasets):
    _, shipments, _ = datasets
    assert shipments["First Line Count"].eq(1).all()


def test_single_freight_and_weight(datasets):
    _, _, eligible = datasets
    assert eligible["Freight Count"].eq(1).all()
    assert eligible["Weight Count"].eq(1).all()


def test_positive_weight(datasets):
    _, _, eligible = datasets
    assert eligible[WEIGHT].gt(0).all()


def test_complete_insurance(datasets):
    _, _, eligible = datasets
    assert eligible["Insurance Complete"].all()


def test_target_identity(datasets):
    _, _, eligible = datasets

    np.testing.assert_allclose(
        eligible[TARGET],
        eligible[FREIGHT] + eligible[INSURANCE],
    )


def test_financial_reconciliation(datasets):
    _, _, eligible = datasets

    assert eligible[FREIGHT].sum() == pytest.approx(
        67540938.75, abs=0.01
    )

    assert eligible[INSURANCE].sum() == pytest.approx(
        2239504.64, abs=0.01
    )

    assert eligible[TARGET].sum() == pytest.approx(
        69780443.39, abs=0.01
    )


def test_cost_efficiency_finite(datasets):
    _, _, eligible = datasets

    assert np.isfinite(
        eligible["Logistics Cost per Kg"]
    ).all()


def test_multiline_shipments(datasets):
    _, _, eligible = datasets

    assert (
        eligible["Line Item Count"].gt(1).sum()
        == 1196
    )


def test_zero_weight_excluded(datasets):
    _, shipments, eligible = datasets

    assert shipments[WEIGHT].eq(0).sum() == 1
    assert eligible[WEIGHT].eq(0).sum() == 0


def test_invalid_reference_rejected(datasets):
    raw, _, _ = datasets

    corrupted = raw.copy()

    idx = corrupted.index[
        corrupted[FREIGHT].astype(str).str.contains(
            "ID#:", regex=False
        )
    ][0]

    corrupted.loc[idx, FREIGHT] = (
        "See shipment (ID#:999999999)"
    )

    with pytest.raises(ValueError, match="invalid references"):
        build_shipments(corrupted)
