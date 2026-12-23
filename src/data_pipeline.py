"""Validated shipment-level data construction."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = (
    ROOT / "data" / "SCMS_Delivery_History_Dataset.csv"
)

SHIPMENT_KEY = "ASN/DN #"
FREIGHT = "Freight Cost (USD)"
WEIGHT = "Weight (Kilograms)"
INSURANCE = "Line Item Insurance (USD)"
TARGET = "Total Logistics Cost (USD)"

CONSTANT_COLUMNS = [
    "Country",
    "Project Code",
    "PQ #",
    "PO / SO #",
    "Managed By",
    "Fulfill Via",
    "Vendor INCO Term",
    "Shipment Mode",
    "Vendor",
    "Product Group",
]


def load_raw_data(path=RAW_DATA):
    """Load the original dataset without modifying it."""

    df = pd.read_csv(path)

    required = {
        "ID",
        SHIPMENT_KEY,
        FREIGHT,
        WEIGHT,
        INSURANCE,
        "First Line Designation",
        "Line Item Value",
        "Line Item Quantity",
        "Item Description",
        "Manufacturing Site",
        "Sub Classification",
        "Scheduled Delivery Date",
        *CONSTANT_COLUMNS,
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df["ID"].isna().any():
        raise ValueError("Missing record IDs detected.")

    if df["ID"].duplicated().any():
        raise ValueError("Duplicate record IDs detected.")

    if df[SHIPMENT_KEY].isna().any():
        raise ValueError("Missing shipment identifiers.")

    return df


def validate_references(df):
    """Ensure references point to first lines in the same shipment."""

    lookup = df.set_index("ID")

    for col in [FREIGHT, WEIGHT]:

        refs = pd.to_numeric(
            df[col].astype(str).str.extract(
                r"ID#:\s*(\d+)",
                expand=False,
            ),
            errors="coerce",
        )

        has_reference = refs.notna()

        target_group = refs.map(
            lookup[SHIPMENT_KEY]
        )

        target_first = refs.map(
            lookup["_first_line"]
        )

        invalid = has_reference & (
            ~refs.isin(df["ID"])
            | ~target_group.eq(df[SHIPMENT_KEY])
            | ~target_first.eq(True)
        )

        if invalid.any():
            raise ValueError(
                f"{col}: {invalid.sum()} invalid references"
            )


def category_summary(series):
    """Represent mixed and missing shipment categories."""

    values = series.dropna().unique()

    if len(values) == 0:
        return "Unknown"

    if len(values) == 1:
        return str(values[0])

    return "Mixed"


def build_shipments(raw):
    """Aggregate line items into one record per shipment."""

    df = raw.copy()

    df["_first_line"] = (
        df["First Line Designation"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("yes")
    )

    for source, destination in [
        (FREIGHT, "_freight"),
        (WEIGHT, "_weight"),
        (INSURANCE, "_insurance"),
    ]:
        df[destination] = pd.to_numeric(
            df[source],
            errors="coerce",
        )

    for col in ["_freight", "_weight", "_insurance"]:
        numeric = df[col].dropna()

        if not np.isfinite(numeric).all():
            raise ValueError(f"Non-finite values in {col}")

        if numeric.lt(0).any():
            raise ValueError(f"Negative values in {col}")

    validate_references(df)

    if (
        (~df["_first_line"])
        & df["_freight"].notna()
    ).any():
        raise ValueError(
            "Numeric freight found on non-first lines."
        )

    if (
        (~df["_first_line"])
        & df["_weight"].notna()
    ).any():
        raise ValueError(
            "Numeric weight found on non-first lines."
        )

    df["_scheduled_date"] = pd.to_datetime(
        df["Scheduled Delivery Date"],
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )

    groups = df.groupby(
        SHIPMENT_KEY,
        sort=True,
        dropna=False,
    )

    shipment = pd.DataFrame(index=groups.size().index)

    shipment["Line Item Count"] = groups.size()

    shipment["First Line Count"] = (
        groups["_first_line"].sum()
    )

    shipment["Freight Count"] = (
        groups["_freight"].count()
    )

    shipment["Weight Count"] = (
        groups["_weight"].count()
    )

    shipment["Insurance Count"] = (
        groups["_insurance"].count()
    )

    shipment["Insurance Complete"] = (
        shipment["Insurance Count"]
        .eq(shipment["Line Item Count"])
    )

    shipment[FREIGHT] = (
        groups["_freight"].sum(min_count=1)
    )

    shipment[WEIGHT] = (
        groups["_weight"].sum(min_count=1)
    )

    shipment[INSURANCE] = (
        groups["_insurance"].sum(min_count=1)
        .where(shipment["Insurance Complete"])
    )

    shipment["Shipment Value (USD)"] = (
        groups["Line Item Value"].sum(min_count=1)
    )

    shipment["Total Pack Quantity"] = (
        groups["Line Item Quantity"].sum(min_count=1)
    )

    shipment["Unique Products"] = (
        groups["Item Description"].nunique()
    )

    shipment["Manufacturing Site Count"] = (
        groups["Manufacturing Site"].nunique()
    )

    shipment["Sub Classification Count"] = (
        groups["Sub Classification"].nunique()
    )

    shipment["Manufacturing Site"] = (
        groups["Manufacturing Site"]
        .agg(category_summary)
    )

    shipment["Sub Classification"] = (
        groups["Sub Classification"]
        .agg(category_summary)
    )

    for col in CONSTANT_COLUMNS:
        shipment[col] = groups[col].agg(
            category_summary
        )

    shipment["Country Count"] = (
        groups["Country"].nunique()
    )

    shipment["Project Count"] = (
        groups["Project Code"].nunique()
    )

    shipment["PO Count"] = (
        groups["PO / SO #"].nunique()
    )

    shipment["Scheduled Date Earliest"] = (
        groups["_scheduled_date"].min()
    )

    shipment["Scheduled Date Latest"] = (
        groups["_scheduled_date"].max()
    )

    shipment["Scheduled Date Spread"] = (
        shipment["Scheduled Date Latest"]
        - shipment["Scheduled Date Earliest"]
    ).dt.days

    shipment["Scheduled Date Complete"] = (
        groups["_scheduled_date"].count()
        .eq(shipment["Line Item Count"])
    )

    checks = pd.DataFrame({
        "Invalid first line":
            shipment["First Line Count"].ne(1),

        "Missing or ambiguous freight":
            shipment["Freight Count"].ne(1),

        "Missing or ambiguous weight":
            shipment["Weight Count"].ne(1),

        "Non-positive weight":
            shipment[WEIGHT].le(0),

        "Incomplete insurance":
            ~shipment["Insurance Complete"],

        "Inconsistent country":
            shipment["Country Count"].ne(1),

        "Inconsistent project":
            shipment["Project Count"].ne(1),

        "Inconsistent purchase order":
            shipment["PO Count"].ne(1),
    })

    shipment["Eligible"] = ~checks.any(axis=1)

    shipment["Exclusion Reason"] = checks.apply(
        lambda row: "; ".join(
            row.index[row.to_numpy()]
        ),
        axis=1,
    )

    shipment[TARGET] = (
        shipment[FREIGHT]
        + shipment[INSURANCE]
    )

    eligible = shipment.loc[
        shipment["Eligible"]
    ].copy()

    eligible["Logistics Cost per Kg"] = (
        eligible[TARGET] / eligible[WEIGHT]
    )

    if not eligible.index.is_unique:
        raise ValueError(
            "Duplicate aggregated shipment identifiers."
        )

    if not np.isfinite(
        eligible[TARGET]
    ).all():
        raise ValueError("Invalid target values.")

    if not np.isfinite(
        eligible["Logistics Cost per Kg"]
    ).all():
        raise ValueError("Invalid cost efficiency values.")

    return (
        shipment.reset_index(),
        eligible.reset_index(),
    )


def main():

    raw = load_raw_data()

    shipments, eligible = build_shipments(raw)

    output_dir = ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    shipments.to_csv(
        output_dir / "shipment_audit.csv",
        index=False,
    )

    eligible.to_csv(
        output_dir / "shipments_validated.csv",
        index=False,
    )

    print("\n===== VALIDATED DATA PIPELINE =====")

    print("Raw line items:", len(raw))
    print("Unique shipments:", len(shipments))
    print("Eligible shipments:", len(eligible))

    print(
        "Excluded shipments:",
        len(shipments) - len(eligible),
    )

    print(
        "Coverage (%):",
        round(100 * len(eligible) / len(shipments), 2),
    )

    print(
        "Eligible multi-line shipments:",
        eligible["Line Item Count"].gt(1).sum(),
    )

    print(
        "Total freight:",
        f"${eligible[FREIGHT].sum():,.2f}",
    )

    print(
        "Total insurance:",
        f"${eligible[INSURANCE].sum():,.2f}",
    )

    print(
        "Total logistics cost:",
        f"${eligible[TARGET].sum():,.2f}",
    )

    print(
        "Incomplete scheduled dates:",
        (~eligible["Scheduled Date Complete"]).sum(),
    )

    print("\nExclusion reasons:")

    print(
        shipments.loc[
            ~shipments["Eligible"],
            "Exclusion Reason",
        ].value_counts().to_string()
    )

    print("\nTarget summary:")

    print(
        eligible[TARGET].describe().to_string()
    )

    print("\nOutput directory:", output_dir)

    print("\nDATA PIPELINE COMPLETED")


if __name__ == "__main__":
    main()
