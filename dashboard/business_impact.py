"""Interactive management impact simulator."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.business_impact import calculate_impact


ROOT = Path(__file__).resolve().parents[1]


def render_impact(scenario):

    st.header("Business Impact Simulator")

    st.write(
        "Evaluate the potential operational value of "
        "risk-prioritized shipment expenditure reviews."
    )

    summary = pd.read_csv(
        ROOT / "reports" / "risk_summary.csv"
    )

    row = summary.loc[
        summary["Scenario"].eq(scenario)
    ].iloc[0]

    total = int(row["Shipments"])
    priority = int(row["High and Critical"])
    deviation = float(row["Positive Deviation"])
    priority_deviation = float(
        row["Priority Positive Deviation"]
    )

    st.caption(
        f"Historical evaluation scenario: {scenario}"
    )

    st.subheader("1. Verified historical evidence")

    a, b, c, d = st.columns(4)

    a.metric("Total shipments", f"{total:,}")
    b.metric("Priority shipments", f"{priority:,}")
    c.metric(
        "Positive deviations",
        f"${deviation:,.0f}",
    )
    d.metric(
        "Priority deviations",
        f"${priority_deviation:,.0f}",
    )

    st.subheader("2. Business assumptions")

    a, b, c = st.columns(3)

    minutes = a.number_input(
        "Detailed review minutes per shipment",
        min_value=0,
        max_value=480,
        value=30,
        step=5,
    )

    hourly_cost = b.number_input(
        "Analyst hourly cost (USD)",
        min_value=0.0,
        value=25.0,
        step=5.0,
    )

    recovery_pct = c.slider(
        "Hypothetical recoverable share (%)",
        min_value=0.0,
        max_value=100.0,
        value=1.0,
        step=0.5,
    )

    result = calculate_impact(
        total_shipments=total,
        priority_shipments=priority,
        total_positive_deviation=deviation,
        priority_positive_deviation=priority_deviation,
        review_minutes=minutes,
        hourly_cost=hourly_cost,
        recovery_pct=recovery_pct,
    )

    st.subheader("3. Potential operational impact")

    a, b, c = st.columns(3)

    a.metric(
        "Fewer detailed reviews",
        f"{result['avoided_reviews']:,}",
    )

    b.metric(
        "Review workload reduction",
        f"{result['workload_reduction_pct']:.2f}%",
    )

    c.metric(
        "Positive deviations captured",
        f"{result['deviation_capture_pct']:.2f}%",
    )

    comparison = pd.DataFrame({
        "Review strategy": [
            "Review all shipments",
            "Risk-prioritized review",
        ],
        "Detailed review hours": [
            result["conventional_hours"],
            result["prioritized_hours"],
        ],
    })

    st.bar_chart(
        comparison,
        x="Review strategy",
        y="Detailed review hours",
    )

    a, b = st.columns(2)

    a.metric(
        "Potential hours released",
        f"{result['released_hours']:,.1f}",
    )

    b.metric(
        "Equivalent labor capacity value",
        f"${result['labor_capacity_value']:,.2f}",
    )

    st.subheader("4. Hypothetical financial recovery")

    st.metric(
        "Scenario-based recoverable expenditure",
        f"${result['hypothetical_recovery']:,.2f}",
    )

    st.warning(
        "Recovery is an assumption, not an observed "
        "financial outcome. Positive deviations are not "
        "confirmed overcharges."
    )

    st.subheader("5. Management trade-off")

    st.metric(
        "Positive deviations outside priority set",
        f"${result['unprioritized_deviation']:,.2f}",
    )

    st.write(
        "Prioritization reduces detailed review workload "
        "but leaves some expenditure deviations outside "
        "the priority queue. Routine financial controls "
        "should remain in place."
    )

    st.caption(
        "The workload comparison assumes equal review "
        "time per shipment and excludes implementation, "
        "monitoring and routine screening costs. Released "
        "labor capacity is not necessarily cash savings."
    )

    export = {
        "scenario": scenario,
        "review_minutes": minutes,
        "hourly_cost": hourly_cost,
        "assumed_recovery_pct": recovery_pct,
        "total_positive_deviation": deviation,
        "priority_positive_deviation": priority_deviation,
        **result,
    }

    st.download_button(
        "Download business impact scenario (CSV)",
        data=pd.DataFrame([export]).to_csv(index=False),
        file_name="business_impact_scenario.csv",
        mime="text/csv",
    )
