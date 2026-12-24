"""Manager-operated shipment cost estimation and review."""

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from src.features import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

from src.data_pipeline import (
    SHIPMENT_KEY,
    WEIGHT,
    FREIGHT,
    INSURANCE,
)

from src.inference import (
    load_model_bundle,
    estimate_shipments,
)

from src.business_review import (
    load_risk_reference,
    review_expenditure,
)


ROOT = Path(__file__).resolve().parents[1]

SCENARIO = "temporal"

STATE_KEY = "business_confirmed_estimate"
REVIEW_KEY = "business_completed_review"

DERIVED_FEATURES = {
    "Scheduled Year",
    "Scheduled Month",
    "Scheduled Quarter",
}


def currency(value):
    return f"${value:,.2f}"


@st.cache_data
def load_historical_shipments():

    df = pd.read_csv(
        ROOT / "reports" / "test_predictions.csv"
    )

    return df.loc[
        df["Scenario"].eq(SCENARIO)
    ].copy()


@st.cache_resource
def get_model():
    return load_model_bundle(SCENARIO)


@st.cache_data
def get_reference():
    return load_risk_reference(SCENARIO)


def planning_inputs(row):

    columns = [
        col for col in FEATURES
        if col not in DERIVED_FEATURES
    ] + ["Scheduled Date Earliest"]

    return row[columns].to_dict()


def reset_workspace():

    st.session_state.pop(STATE_KEY, None)
    st.session_state.pop(REVIEW_KEY, None)

    for key in list(st.session_state):
        if key.startswith("business_actual_"):
            del st.session_state[key]


def render_workspace():

    st.header("Shipment Cost Workspace")

    st.write(
        "Estimate logistics expenditure, compare actual "
        "charges and identify shipments requiring review."
    )

    st.caption(
        "Decision-support prototype using a historical "
        "XGBoost model and temporal validation reference."
    )

    st.info(
        "Historical data covers 2007–2015. "
        "Custom shipment estimates are exploratory and "
        "are not validated current-market freight quotes."
    )

    try:
        historical = load_historical_shipments()
        bundle = get_model()
        reference = get_reference()

    except (FileNotFoundError, ValueError) as exc:

        st.error(f"Workspace unavailable: {exc}")

        st.code(
            "python -m src.data_pipeline\n"
            "python -m src.benchmark"
        )

        return

    st.button(
        "Start a new shipment review",
        key="business_reset",
        on_click=reset_workspace,
    )

    confirmed = st.session_state.get(STATE_KEY)

    if confirmed is None:

        render_planning(historical, bundle)

    else:

        render_confirmed(confirmed)

        render_actual_expenditure(
            confirmed,
            reference,
        )

        result = st.session_state.get(REVIEW_KEY)

        if result is not None:
            render_review(result)


def render_planning(historical, bundle):

    st.subheader("1. Shipment planning")

    mode = st.radio(
        "Operating mode",
        [
            "Historical demonstration",
            "Custom shipment",
        ],
        horizontal=True,
        key="business_mode",
    )

    ids = sorted(
        historical[SHIPMENT_KEY]
        .astype(str)
        .unique()
        .tolist()
    )

    default_index = (
        ids.index("DN-3489")
        if "DN-3489" in ids
        else 0
    )

    selected_id = st.selectbox(
        "Historical shipment / input template",
        ids,
        index=default_index,
        key="business_template",
    )

    row = historical.loc[
        historical[SHIPMENT_KEY]
        .astype(str)
        .eq(selected_id)
    ].iloc[0]

    inputs = planning_inputs(row)

    if mode == "Historical demonstration":

        shipment_id = selected_id

        st.caption(
            "Replay a held-out shipment. Actual expenditure "
            "is withheld until the estimate is confirmed."
        )

        a, b, c, d = st.columns(4)

        a.metric("Destination", str(inputs["Country"]))
        b.metric("Transport", str(inputs["Shipment Mode"]))
        c.metric("Weight", f"{inputs[WEIGHT]:,.0f} kg")
        d.metric(
            "Shipment value",
            currency(inputs["Shipment Value (USD)"]),
        )

        with st.expander("View complete planning inputs"):
            st.dataframe(
                pd.DataFrame(
                    inputs.items(),
                    columns=["Feature", "Value"],
                ).astype(str),
                hide_index=True,
            )

        submitted = st.button(
            "Generate and confirm estimate",
            type="primary",
            key="business_replay_estimate",
        )

    else:

        st.caption(
            "Modify the historical template to explore "
            "a hypothetical shipment."
        )

        with st.form("business_custom_inputs"):

            shipment_id = st.text_input(
                "Shipment ID",
                value="CUSTOM-001",
            )

            left, right = st.columns(2)

            with left:

                inputs[WEIGHT] = st.number_input(
                    "Shipment weight (kg)",
                    min_value=0.01,
                    value=float(inputs[WEIGHT]),
                )

                inputs["Shipment Value (USD)"] = (
                    st.number_input(
                        "Shipment commercial value (USD)",
                        min_value=0.0,
                        value=float(
                            inputs["Shipment Value (USD)"]
                        ),
                    )
                )

                inputs["Scheduled Date Earliest"] = (
                    st.date_input(
                        "Scheduled delivery date",
                        value=pd.Timestamp(
                            inputs["Scheduled Date Earliest"]
                        ).date(),
                    )
                )

            with right:

                for col in ["Country", "Shipment Mode"]:

                    options = sorted(
                        set(
                            historical[col]
                            .fillna("Unknown")
                            .astype(str)
                        )
                        | {str(inputs[col])}
                    )

                    inputs[col] = st.selectbox(
                        col,
                        options,
                        index=options.index(
                            str(inputs[col])
                        ),
                    )

            with st.expander("Additional operational inputs"):

                for col in NUMERIC_FEATURES:

                    if col in DERIVED_FEATURES:
                        continue

                    if col in [
                        WEIGHT,
                        "Shipment Value (USD)",
                    ]:
                        continue

                    if col == "Scheduled Date Spread":

                        inputs[col] = st.number_input(
                            col,
                            min_value=0,
                            value=int(inputs[col]),
                            step=1,
                        )

                    else:

                        inputs[col] = st.number_input(
                            col,
                            min_value=1,
                            value=max(1, int(inputs[col])),
                            step=1,
                        )

                for col in CATEGORICAL_FEATURES:

                    if col in ["Country", "Shipment Mode"]:
                        continue

                    options = sorted(
                        set(
                            historical[col]
                            .fillna("Unknown")
                            .astype(str)
                        )
                        | {str(inputs[col])}
                    )

                    inputs[col] = st.selectbox(
                        col,
                        options,
                        index=options.index(
                            str(inputs[col])
                        ),
                    )

            submitted = st.form_submit_button(
                "Generate and confirm estimate",
                type="primary",
            )

    if submitted:

        try:

            if not str(shipment_id).strip():
                raise ValueError("Shipment ID is required.")

            estimate = float(
                estimate_shipments(bundle, inputs)[0]
            )

            confirmed = {
                "shipment_id": str(shipment_id),
                "mode": mode,
                "inputs": dict(inputs),
                "estimate": estimate,
                "model": bundle["name"],
                "scenario": SCENARIO,
                "confirmed_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            if mode == "Historical demonstration":

                confirmed["historical_freight"] = float(
                    row[FREIGHT]
                )

                confirmed["historical_insurance"] = float(
                    row[INSURANCE]
                )

            st.session_state[STATE_KEY] = confirmed

            st.session_state.pop(REVIEW_KEY, None)

            st.rerun()

        except ValueError as exc:

            st.error(str(exc))


def render_confirmed(confirmed):

    st.subheader("2. Confirmed cost estimate")

    st.success(
        "Estimate confirmed for this application session."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Shipment",
        confirmed["shipment_id"],
    )

    b.metric(
        "Estimated logistics cost",
        currency(confirmed["estimate"]),
    )

    c.metric(
        "Shipment weight",
        f"{confirmed['inputs'][WEIGHT]:,.2f} kg",
    )

    st.caption(
        f"Model: {confirmed['model']} | "
        f"Scenario: {confirmed['scenario']} | "
        f"Confirmed: {confirmed['confirmed_at']}"
    )

    st.caption(
        "The estimate remains fixed during expenditure "
        "review. Start a new review to change planning inputs."
    )


def render_actual_expenditure(confirmed, reference):

    st.subheader("3. Record actual expenditure")

    historical_mode = (
        confirmed["mode"] == "Historical demonstration"
    )

    if historical_mode:

        st.caption(
            "The following charges are recorded historical "
            "values, not newly extracted invoices."
        )

    with st.form("business_actual_form"):

        a, b = st.columns(2)

        with a:

            freight = st.number_input(
                "Actual freight cost (USD)",
                min_value=0.0,
                value=(
                    confirmed["historical_freight"]
                    if historical_mode else 0.0
                ),
                format="%.2f",
                disabled=historical_mode,
                key="business_actual_freight",
            )

        with b:

            insurance = st.number_input(
                "Actual insurance cost (USD)",
                min_value=0.0,
                value=(
                    confirmed["historical_insurance"]
                    if historical_mode else 0.0
                ),
                format="%.2f",
                disabled=historical_mode,
                key="business_actual_insurance",
            )

        submitted = st.form_submit_button(
            "Compare expenditure and assess risk",
            type="primary",
        )

    if submitted:

        try:

            result = review_expenditure(
                shipment_id=confirmed["shipment_id"],
                estimated_cost=confirmed["estimate"],
                actual_freight=freight,
                actual_insurance=insurance,
                weight_kg=confirmed["inputs"][WEIGHT],
                reference=reference,
            )

            result["operating_mode"] = confirmed["mode"]
            result["model"] = confirmed["model"]
            result["scenario"] = confirmed["scenario"]
            result["estimate_confirmed_at"] = (
                confirmed["confirmed_at"]
            )

            st.session_state[REVIEW_KEY] = result

        except ValueError as exc:

            st.session_state.pop(REVIEW_KEY, None)
            st.error(str(exc))


def render_review(result):

    st.subheader("4. Financial assessment")

    a, b, c = st.columns(3)

    a.metric(
        "Estimated cost",
        currency(result["estimated_cost"]),
    )

    b.metric(
        "Actual expenditure",
        currency(result["actual_cost"]),
    )

    c.metric(
        "Cost variance",
        currency(result["variance"]),
        delta=(
            f"{result['variance_pct']:+.2f}%"
            if result["variance_pct"] is not None
            else None
        ),
        delta_color="inverse",
    )

    comparison = pd.DataFrame({
        "Expenditure": [
            "Estimated cost",
            "Actual cost",
        ],
        "USD": [
            result["estimated_cost"],
            result["actual_cost"],
        ],
    })

    st.bar_chart(
        comparison,
        x="Expenditure",
        y="USD",
    )

    st.subheader("5. Investigation assessment")

    a, b, c = st.columns(3)

    a.metric(
        "Review category",
        result["risk_category"],
    )

    b.metric(
        "Priority score",
        f"{result['risk_score'] * 100:.2f}/100",
    )

    c.metric(
        "Actual cost per kg",
        currency(result["actual_cost_per_kg"]),
    )

    components = pd.DataFrame({
        "Indicator": [
            "Total expenditure",
            "Cost per kilogram",
            "Positive cost deviation",
        ],
        "Reference percentile (%)": [
            result["cost_percentile"] * 100,
            result["efficiency_percentile"] * 100,
            result["deviation_percentile"] * 100,
        ],
        "Weight (%)": [30, 30, 40],
    })

    st.dataframe(
        components.round(2),
        hide_index=True,
    )

    st.caption(
        "The score measures relative investigation "
        "priority, not the probability of fraud."
    )

    if result["review_priority"]:

        st.warning(result["recommendation"])

    else:

        st.info(result["recommendation"])

    st.markdown("**Management review checklist**")

    st.markdown(
        "- Reconcile recorded freight and insurance charges.\n"
        "- Compare charges with agreed contractual rates.\n"
        "- Verify shipment weight and transport mode.\n"
        "- Investigate applicable surcharges and handling costs.\n"
        "- Document justified deviations and model limitations."
    )

    st.caption(
        "These are suggested review actions, not detected "
        "causes of the observed expenditure."
    )

    st.warning(result["disclaimer"])

    st.download_button(
        "Download shipment review (CSV)",
        data=pd.DataFrame([result]).to_csv(index=False),
        file_name="shipment_expenditure_review.csv",
        mime="text/csv",
        key="business_download",
    )
