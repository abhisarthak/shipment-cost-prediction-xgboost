"""Scenario-based operational and financial impact."""

import math


def calculate_impact(
    total_shipments,
    priority_shipments,
    total_positive_deviation,
    priority_positive_deviation,
    review_minutes,
    hourly_cost,
    recovery_pct,
):
    values = [
        total_shipments,
        priority_shipments,
        total_positive_deviation,
        priority_positive_deviation,
        review_minutes,
        hourly_cost,
        recovery_pct,
    ]

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Inputs must be finite.")

    if any(v < 0 for v in values):
        raise ValueError("Inputs must be nonnegative.")

    if total_shipments <= 0:
        raise ValueError("Shipment count must be positive.")

    if (
        int(total_shipments) != total_shipments
        or int(priority_shipments) != priority_shipments
    ):
        raise ValueError("Shipment counts must be integers.")

    if priority_shipments > total_shipments:
        raise ValueError("Invalid priority shipment count.")

    if priority_positive_deviation > total_positive_deviation:
        raise ValueError("Invalid priority deviation.")

    if recovery_pct > 100:
        raise ValueError("Recovery percentage exceeds 100.")

    avoided_reviews = total_shipments - priority_shipments

    conventional_hours = (
        total_shipments * review_minutes / 60
    )

    prioritized_hours = (
        priority_shipments * review_minutes / 60
    )

    released_hours = (
        avoided_reviews * review_minutes / 60
    )

    return {
        "total_shipments": total_shipments,
        "priority_shipments": priority_shipments,
        "avoided_reviews": avoided_reviews,
        "workload_reduction_pct": (
            100 * avoided_reviews / total_shipments
        ),
        "deviation_capture_pct": (
            100 * priority_positive_deviation
            / total_positive_deviation
            if total_positive_deviation > 0 else 0
        ),
        "unprioritized_deviation": (
            total_positive_deviation
            - priority_positive_deviation
        ),
        "conventional_hours": conventional_hours,
        "prioritized_hours": prioritized_hours,
        "released_hours": released_hours,
        "labor_capacity_value": released_hours * hourly_cost,
        "hypothetical_recovery": (
            priority_positive_deviation
            * recovery_pct / 100
        ),
    }
