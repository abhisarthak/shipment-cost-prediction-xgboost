"""Reproducible random, grouped and temporal partitions."""

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit,
)


RANDOM_STATE = 42


def random_split(df):

    indices = np.arange(len(df))

    train_val, test = train_test_split(
        indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    train, validation = train_test_split(
        train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    return train, validation, test


def grouped_split(df, group_column):

    indices = np.arange(len(df))
    groups = df[group_column].to_numpy()

    outer = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    train_val, test = next(
        outer.split(indices, groups=groups)
    )

    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    train_relative, val_relative = next(
        inner.split(
            train_val,
            groups=groups[train_val],
        )
    )

    train = train_val[train_relative]
    validation = train_val[val_relative]

    partitions = [
        set(groups[train]),
        set(groups[validation]),
        set(groups[test]),
    ]

    assert not partitions[0] & partitions[1]
    assert not partitions[0] & partitions[2]
    assert not partitions[1] & partitions[2]

    return train, validation, test


def temporal_split(df):

    dates = pd.to_datetime(
        df["Scheduled Date Earliest"],
        errors="raise",
    )

    latest = pd.to_datetime(
        df["Scheduled Date Latest"],
        errors="raise",
    )

    ordered_dates = dates.sort_values()

    validation_cutoff = ordered_dates.iloc[
        int(0.60 * len(df))
    ]

    test_cutoff = ordered_dates.iloc[
        int(0.80 * len(df))
    ]

    train = np.flatnonzero(
        (dates < validation_cutoff)
        & (latest < validation_cutoff)
    )

    validation = np.flatnonzero(
        (dates >= validation_cutoff)
        & (dates < test_cutoff)
        & (latest < test_cutoff)
    )

    test = np.flatnonzero(
        dates >= test_cutoff
    )

    assert latest.iloc[train].max() < (
        dates.iloc[validation].min()
    )

    assert latest.iloc[validation].max() < (
        dates.iloc[test].min()
    )

    return train, validation, test


def build_splits(df):

    return {
        "random": random_split(df),

        "purchase_order_grouped": grouped_split(
            df, "PO / SO #"
        ),

        "project_grouped": grouped_split(
            df, "Project Code"
        ),

        "temporal": temporal_split(df),
    }


def validate_split(df, split):

    train, validation, test = split

    partitions = [
        set(train),
        set(validation),
        set(test),
    ]

    assert all(len(p) > 0 for p in partitions)

    assert not partitions[0] & partitions[1]
    assert not partitions[0] & partitions[2]
    assert not partitions[1] & partitions[2]

    combined = set.union(*partitions)

    assert combined.issubset(
        set(range(len(df)))
    )

    return len(combined)


if __name__ == "__main__":

    from src.data_pipeline import (
        load_raw_data,
        build_shipments,
        TARGET,
    )

    _, df = build_shipments(load_raw_data())

    dates = pd.to_datetime(
        df["Scheduled Date Earliest"]
    )

    for name, split in build_splits(df).items():

        covered = validate_split(df, split)

        train, validation, test = split

        print(f"\n===== {name.upper()} =====")

        for label, idx in [
            ("Train", train),
            ("Validation", validation),
            ("Test", test),
        ]:

            subset = df.iloc[idx]

            print(
                label,
                "| Records:", len(idx),
                "| Percentage:",
                round(100 * len(idx) / len(df), 2),
                "| Mean target:",
                round(subset[TARGET].mean(), 2),
            )

            print(
                "Date range:",
                dates.iloc[idx].min().date(),
                "to",
                dates.iloc[idx].max().date(),
            )

        print("Total covered:", covered)
        print("Purged records:", len(df) - covered)

        for col in [
            "Project Code",
            "PQ #",
            "PO / SO #",
            "ASN/DN #",
        ]:

            train_groups = set(
                df.iloc[train][col]
            )

            test_groups = set(
                df.iloc[test][col]
            )

            print(
                col,
                "| Train-test overlap:",
                len(train_groups & test_groups),
            )

    print("\nALL SPLIT CHECKS COMPLETED")
