"""Audited shipment cost and risk intelligence dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure repository modules are importable on Streamlit Cloud.
import sys
from pathlib import Path as _BootstrapPath

_REPO_ROOT = _BootstrapPath(__file__).resolve().parents[1]

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dashboard.business_workspace import render_workspace
from dashboard.business_impact import render_impact


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

SCENARIOS = {
    "Random holdout": "random",
    "Purchase order grouped": "purchase_order_grouped",
    "Project grouped": "project_grouped",
    "Temporal holdout": "temporal",
}

RISK_ORDER = ["Low", "Medium", "High", "Critical"]

RISK_COLORS = {
    "Low": "#2E9D78",
    "Medium": "#D4B44C",
    "High": "#E58B42",
    "Critical": "#D95359",
}

SHIPMENT_ID = "ASN/DN #"

st.set_page_config(
    page_title="Global Shipment Intelligence",
    page_icon="🚚",
    layout="wide",
)


@st.cache_data
def load_report(name, modified_ns):
    return pd.read_csv(REPORTS / name)


def report(name):
    path = REPORTS / name

    if not path.exists():
        st.error(f"Required report missing: {name}")
        st.code(
            "python -m src.benchmark\n"
            "python -m src.sensitivity\n"
            "python -m src.risk\n"
            "python -m src.explainability"
        )
        st.stop()

    return load_report(
        name, path.stat().st_mtime_ns
    )


def money(value):
    return f"${value:,.2f}"


def compact_money(value):
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"

    if abs(value) >= 1_000:
        return f"${value / 1_000:,.2f}K"

    return money(value)


def percentage(value):
    return f"{value:.2f}%"


def chart(fig):
    fig.update_layout(
        margin=dict(l=20, r=20, t=45, b=20),
        legend_title_text="",
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
    )


def download(df, filename, key):
    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


risk_all = report("shipment_risk_scores.csv")
risk_summary = report("risk_summary.csv")
test_results = report("test_results.csv")
validation_results = report("validation_results.csv")
shap_global = report("shap_global_importance.csv")
shap_local = report("shap_local_explanations.csv")
shap_verification = report("shap_verification.csv")
feature_sensitivity = report("feature_sensitivity.csv")
risk_sensitivity = report("risk_sensitivity.csv")


st.sidebar.title("Shipment Intelligence")

scenario_label = st.sidebar.selectbox(
    "Evaluation scenario",
    list(SCENARIOS),
)

scenario = SCENARIOS[scenario_label]

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Model Evaluation",
        "Risk Intelligence",
        "Shipment Investigation",
        "SHAP Explainability",
        "Sensitivity & Methodology",
        "Shipment Cost Workspace",
        "Business Impact Simulator",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Historical SCMS shipment data | 2007–2015"
)

st.sidebar.caption(
    "Research and decision-support prototype"
)


def subset(df):
    return df.loc[
        df["Scenario"].eq(scenario)
    ].copy()


risk = subset(risk_all)

summary = subset(risk_summary).iloc[0]

metrics = subset(test_results).iloc[0]

global_shap = subset(shap_global)

local_shap = subset(shap_local)

st.title("Global Shipment Cost & Risk Intelligence")

st.caption(
    f"{scenario_label} | "
    f"{summary['Selected Model']} | "
    f"{len(risk):,} held-out shipments"
)

st.info(
    "Retrospective analysis of historical shipments. "
    "Positive deviations are investigation indicators, "
    "not confirmed overpayments or realized savings."
)


# ==========================================================
# EXECUTIVE OVERVIEW
# ==========================================================

if page == "Executive Overview":

    st.header("Executive overview")

    a, b, c = st.columns(3)

    a.metric(
        "Validated historical shipments",
        "5,991",
    )

    b.metric(
        "Historical logistics expenditure",
        "$69.78M",
    )

    c.metric(
        "Historical shipment coverage",
        "85.22%",
    )

    st.caption(
        "Historical dataset totals: "
        "5,991 eligible shipments out of 7,030. "
        "These audited dataset-wide figures are fixed "
        "and do not change with the scenario selector."
    )

    st.divider()

    st.subheader("Selected evaluation population")

    a, b, c, d = st.columns(4)

    a.metric(
        "Test shipments",
        f"{len(risk):,}",
    )

    b.metric(
        "Actual expenditure",
        compact_money(summary["Actual Total"]),
    )

    c.metric(
        "Predicted expenditure",
        compact_money(summary["Predicted Total"]),
    )

    d.metric(
        "Positive deviations",
        compact_money(summary["Positive Deviation"]),
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "High and critical",
        int(summary["High and Critical"]),
    )

    b.metric(
        "Test R²",
        f"{metrics['R2']:.4f}",
    )

    c.metric(
        "MAE reduction",
        percentage(metrics["MAE Improvement (%)"]),
    )

    d.metric(
        "Aggregate prediction error",
        percentage(metrics["Aggregate Error (%)"]),
    )

    left, right = st.columns(2)

    with left:

        totals = pd.DataFrame({
            "Measure": ["Actual", "Predicted"],
            "USD": [
                summary["Actual Total"],
                summary["Predicted Total"],
            ],
        })

        chart(px.bar(
            totals,
            x="Measure",
            y="USD",
            color="Measure",
            title="Actual versus predicted expenditure",
        ))

    with right:

        counts = pd.DataFrame({
            "Category": RISK_ORDER,
            "Shipments": [
                int(summary[k])
                for k in RISK_ORDER
            ],
        })

        chart(px.pie(
            counts,
            names="Category",
            values="Shipments",
            color="Category",
            color_discrete_map=RISK_COLORS,
            hole=0.55,
            title="Investigation priority distribution",
        ))

    priority_share = (
        100 * summary["High and Critical"]
        / summary["Shipments"]
    )

    deviation_share = (
        100 * summary["Priority Positive Deviation"]
        / summary["Positive Deviation"]
        if summary["Positive Deviation"] > 0
        else 0
    )

    st.subheader("Investigation concentration")

    a, b, c = st.columns(3)

    a.metric(
        "Share of shipments prioritized",
        percentage(priority_share),
    )

    b.metric(
        "Share of positive deviations captured",
        percentage(deviation_share),
    )

    c.metric(
        "Priority positive deviations",
        compact_money(
            summary["Priority Positive Deviation"]
        ),
    )

    st.caption("Share of shipments prioritized")
    st.progress(float(priority_share / 100))

    st.caption("Share of positive deviations captured")
    st.progress(float(deviation_share / 100))

    country = (
        risk.groupby("Country", as_index=False)
        .agg({
            "Actual Cost": "sum",
            "Positive Deviation": "sum",
        })
        .nlargest(15, "Actual Cost")
    )

    chart(px.bar(
        country,
        x="Country",
        y=["Actual Cost", "Positive Deviation"],
        barmode="group",
        title="Top countries by actual expenditure",
    ))


# ==========================================================
# MODEL EVALUATION
# ==========================================================

elif page == "Model Evaluation":

    st.header("Model evaluation")

    a, b, c, d = st.columns(4)

    a.metric("MAE", money(metrics["MAE"]))
    b.metric("RMSE", money(metrics["RMSE"]))
    c.metric("R²", f"{metrics['R2']:.4f}")
    d.metric("WAPE", percentage(metrics["WAPE"]))

    st.write(
        "Models were selected using validation MAE. "
        "Held-out test results evaluate the selected "
        "configuration for each scenario."
    )

    validation = subset(
        validation_results
    ).sort_values("MAE")

    chart(px.bar(
        validation,
        x="Model",
        y="MAE",
        color="Model",
        title="Validation MAE by model configuration",
    ))

    st.dataframe(
        validation[[
            "Model", "Training Records",
            "Validation Records", "MAE",
            "RMSE", "R2", "WAPE", "Bias",
        ]],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Generalization across four scenarios")

    chart(px.bar(
        test_results,
        x="Scenario",
        y=["Baseline MAE", "MAE"],
        barmode="group",
        title="Median baseline versus selected model",
    ))

    st.dataframe(
        test_results[[
            "Scenario", "Selected Model",
            "Test Records", "MAE", "RMSE",
            "R2", "WAPE", "MAE Improvement (%)",
            "Bias", "Aggregate Error (%)",
        ]],
        hide_index=True,
        use_container_width=True,
    )

    left, right = st.columns(2)

    with left:

        fig = px.scatter(
            risk,
            x="Actual Cost",
            y="Predicted Cost",
            color="Risk Category",
            color_discrete_map=RISK_COLORS,
            hover_data=[SHIPMENT_ID],
            title="Actual versus predicted shipment cost",
        )

        upper = float(
            risk[[
                "Actual Cost", "Predicted Cost"
            ]].max().max()
        )

        fig.add_trace(go.Scatter(
            x=[0, upper],
            y=[0, upper],
            mode="lines",
            name="Perfect prediction",
            line=dict(dash="dash", color="gray"),
        ))

        chart(fig)

    with right:

        chart(px.histogram(
            risk,
            x="Residual",
            nbins=50,
            title="Residual distribution",
        ))

    st.caption(
        "Residual = actual minus predicted. "
        "Reported model bias = predicted minus actual. "
        "Negative bias indicates underprediction."
    )

    st.warning(
        "Project-grouped and temporal results are weaker "
        "than random-holdout results. Performance on "
        "future real-world shipments is not established."
    )


# ==========================================================
# RISK INTELLIGENCE
# ==========================================================

elif page == "Risk Intelligence":

    st.header("Risk intelligence")

    st.caption(
        "Risk score = 30% cost percentile + "
        "30% cost/kg percentile + "
        "40% positive deviation percentile."
    )

    a, b, c = st.columns(3)

    categories = a.multiselect(
        "Investigation category",
        RISK_ORDER,
        default=RISK_ORDER,
    )

    countries = b.multiselect(
        "Country",
        sorted(risk["Country"].dropna().unique()),
    )

    modes = c.multiselect(
        "Shipment mode",
        sorted(risk["Shipment Mode"].dropna().unique()),
    )

    minimum_score = st.slider(
        "Minimum risk score",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
    )

    filtered = risk.loc[
        risk["Risk Category"].isin(categories)
        & risk["Risk Score"].ge(minimum_score)
    ].copy()

    if countries:
        filtered = filtered.loc[
            filtered["Country"].isin(countries)
        ]

    if modes:
        filtered = filtered.loc[
            filtered["Shipment Mode"].isin(modes)
        ]

    filtered = filtered.sort_values(
        "Priority Rank"
    )

    a, b, c = st.columns(3)

    a.metric("Filtered shipments", len(filtered))

    b.metric(
        "Actual expenditure",
        compact_money(filtered["Actual Cost"].sum()),
    )

    c.metric(
        "Positive deviations",
        compact_money(
            filtered["Positive Deviation"].sum()
        ),
    )

    if filtered.empty:
        st.warning("No shipments match these filters.")
        st.stop()

    chart(px.scatter(
        filtered,
        x="Actual Cost",
        y="Cost per Kg",
        color="Risk Category",
        color_discrete_map=RISK_COLORS,
        hover_data=[
            SHIPMENT_ID,
            "Country",
            "Positive Deviation",
            "Risk Score",
        ],
        title="Cost exposure and cost efficiency",
    ))

    st.subheader("Ranked investigation queue")

    columns = [
        "Priority Rank",
        SHIPMENT_ID,
        "Country",
        "Shipment Mode",
        "Actual Cost",
        "Predicted Cost",
        "Positive Deviation",
        "Cost per Kg",
        "Risk Score",
        "Risk Category",
    ]

    st.dataframe(
        filtered[columns],
        hide_index=True,
        use_container_width=True,
    )

    download(
        filtered,
        f"{scenario}_investigation_queue.csv",
        "risk_download",
    )

    st.caption(
        "Priority ranks and percentiles are calculated "
        "against the original scenario reference, "
        "not recalculated after filtering."
    )


# ==========================================================
# SHIPMENT INVESTIGATION
# ==========================================================

elif page == "Shipment Investigation":

    st.header("Individual shipment investigation")

    ranked = risk.sort_values("Priority Rank")

    selected = st.selectbox(
        "Shipment identifier",
        ranked[SHIPMENT_ID].tolist(),
    )

    row = ranked.loc[
        ranked[SHIPMENT_ID].eq(selected)
    ].iloc[0]

    explanation = local_shap.loc[
        local_shap[SHIPMENT_ID].eq(selected)
    ].iloc[0]

    a, b, c, d = st.columns(4)

    a.metric(
        "Actual cost",
        money(row["Actual Cost"]),
    )

    b.metric(
        "Predicted cost",
        money(row["Predicted Cost"]),
    )

    c.metric(
        "Positive deviation",
        money(row["Positive Deviation"]),
    )

    d.metric(
        "Investigation category",
        row["Risk Category"],
    )

    a, b, c = st.columns(3)

    a.metric(
        "Risk score",
        f"{row['Risk Score']:.4f}",
    )

    b.metric(
        "Priority rank",
        int(row["Priority Rank"]),
    )

    c.metric(
        "Cost per kg",
        money(row["Cost per Kg"]),
    )

    st.subheader("Shipment characteristics")

    fields = [
        "Country",
        "Project Code",
        "PO / SO #",
        "Shipment Mode",
        "Vendor",
        "Vendor INCO Term",
        "Product Group",
        "Weight (Kilograms)",
        "Shipment Value (USD)",
        "Total Pack Quantity",
        "Line Item Count",
        "Scheduled Date Earliest",
        "Freight Cost (USD)",
        "Line Item Insurance (USD)",
    ]

    details = pd.DataFrame({
        "Characteristic": fields,
        "Value": [str(row[k]) for k in fields],
    })

    st.dataframe(
        details,
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Risk score decomposition")

    components = pd.DataFrame({
        "Component": [
            "Cost exposure",
            "Cost per kg",
            "Positive deviation",
        ],
        "Contribution": [
            0.30 * row["Cost Percentile"],
            0.30 * row["Efficiency Percentile"],
            0.40 * row["Deviation Percentile"],
        ],
    })

    chart(px.bar(
        components,
        x="Component",
        y="Contribution",
        color="Component",
        title="Weighted risk score contributions",
    ))

    st.subheader("Local prediction explanation")

    features = global_shap["Feature"].tolist()

    contributions = pd.DataFrame({
        "Feature": features,
        "SHAP": [
            float(explanation[f])
            for f in features
        ],
    })

    contributions["Magnitude"] = (
        contributions["SHAP"].abs()
    )

    contributions["Direction"] = np.where(
        contributions["SHAP"] >= 0,
        "Increases model output",
        "Decreases model output",
    )

    contributions = contributions.sort_values(
        "Magnitude",
        ascending=False,
    )

    output_space = explanation["Output Space"]

    chart(px.bar(
        contributions.head(12).sort_values("SHAP"),
        x="SHAP",
        y="Feature",
        orientation="h",
        color="Direction",
        color_discrete_map={
            "Increases model output": "#D95359",
            "Decreases model output": "#397BB5",
        },
        title=f"Local SHAP contributions ({output_space})",
    ))

    a, b, c = st.columns(3)

    a.metric(
        "Base model output",
        f"{explanation['Base Value']:.4f}",
    )

    b.metric(
        "Raw model output",
        f"{explanation['Raw Model Output']:.4f}",
    )

    c.metric(
        "Final predicted cost",
        money(explanation["Predicted Cost"]),
    )

    if output_space == "log1p(USD)":
        st.warning(
            "SHAP contributions are in logarithmic "
            "output space, not individual dollar values."
        )
    else:
        st.caption(
            "SHAP contributions explain the raw "
            "monetary model output before clipping."
        )

    st.caption(
        "SHAP explains model predictions, "
        "not the actual cause of a cost deviation."
    )

    download(
        contributions,
        f"{scenario}_{selected}_shap.csv",
        "local_shap_download",
    )


# ==========================================================
# GLOBAL EXPLAINABILITY
# ==========================================================

elif page == "SHAP Explainability":

    st.header("Global model explainability")

    importance = global_shap.sort_values(
        "Mean Absolute SHAP",
        ascending=True,
    )

    space = importance["Output Space"].iloc[0]

    st.caption(f"Model output space: {space}")

    chart(px.bar(
        importance,
        x="Importance Share (%)",
        y="Feature",
        orientation="h",
        title="Grouped global TreeSHAP importance",
        height=650,
    ))

    top = importance.nlargest(
        3, "Mean Absolute SHAP"
    )

    a, b, c = st.columns(3)

    for column, (_, row) in zip(
        [a, b, c], top.iterrows()
    ):
        column.metric(
            row["Feature"],
            percentage(row["Importance Share (%)"]),
        )

    st.dataframe(
        global_shap.sort_values("Rank"),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Feature importance across scenarios")

    comparison = shap_global.loc[
        shap_global["Feature"].isin(
            top["Feature"]
        )
    ]

    chart(px.bar(
        comparison,
        x="Scenario",
        y="Importance Share (%)",
        color="Feature",
        barmode="group",
        title="Normalized importance comparison",
    ))

    st.caption(
        "Normalized importance shares describe "
        "relative model reliance. Raw SHAP values "
        "from direct and logarithmic models "
        "are not directly comparable."
    )

    st.subheader("Numerical verification")

    st.dataframe(
        shap_verification,
        hide_index=True,
        use_container_width=True,
    )

    download(
        global_shap,
        f"{scenario}_global_shap.csv",
        "global_shap_download",
    )


# ==========================================================
# SENSITIVITY AND METHODOLOGY
# ==========================================================

elif page == "Business Impact Simulator":

    render_impact(scenario)


elif page == "Shipment Cost Workspace":

    render_workspace()


elif page == "Sensitivity & Methodology":

    st.header("Sensitivity and methodology")

    st.subheader("Shipment weight dependency")

    sensitivity = subset(feature_sensitivity)

    chart(px.bar(
        sensitivity,
        x="Model",
        y="MAE",
        color="Configuration",
        barmode="group",
        title="Validation MAE with and without weight",
    ))

    comparison = sensitivity.pivot(
        index="Model",
        columns="Configuration",
        values="MAE",
    )

    comparison["MAE Increase (%)"] = (
        100 * (
            comparison["Without Weight"]
            / comparison["Full Features"] - 1
        )
    )

    st.dataframe(
        comparison,
        use_container_width=True,
    )

    st.caption(
        "Weight ablation was evaluated on validation "
        "records from the eligible shipment population."
    )

    st.subheader("Risk weight sensitivity")

    sensitivity = subset(risk_sensitivity)

    chart(px.bar(
        sensitivity,
        x="Configuration",
        y="High and Critical",
        color="Configuration",
        title="Investigation workload by risk weights",
    ))

    chart(px.bar(
        sensitivity,
        x="Configuration",
        y="Priority Jaccard",
        color="Configuration",
        title="Priority-set stability versus default",
    ))

    st.dataframe(
        sensitivity[[
            "Configuration",
            "Cost Weight",
            "Efficiency Weight",
            "Deviation Weight",
            "High and Critical",
            "Priority Jaccard",
            "Priority Positive Deviation",
        ]],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Analytical methodology")

    st.markdown(
        """
        1. Aggregate historical line items by shipment ID.
        2. Reconcile freight once per shipment and sum
           insurance across all associated line items.
        3. Validate shipment eligibility and construct
           20 original predictive features.
        4. Benchmark six regression configurations
           across four validation strategies.
        5. Select models using validation MAE.
        6. Evaluate selected models on held-out records.
        7. Calculate reference-based investigation scores.
        8. Explain model outputs using native TreeSHAP.
        """
    )

    st.subheader("Mathematical definitions")

    st.latex(
        r"y_i = F_i + \sum_j I_{ij}"
    )

    st.latex(
        r"D_i = \max(0,y_i-\hat{y}_i)"
    )

    st.latex(
        r"E_i = \frac{y_i}{W_i}"
    )

    st.latex(
        r"R_i=0.30P(y_i)+0.30P(E_i)+0.40P(D_i)"
    )

    st.caption(
        "Zero positive deviation receives zero "
        "deviation-percentile contribution."
    )

    st.subheader("Limitations")

    st.markdown(
        """
        - Historical data does not establish current
          logistics pricing performance.
        - Temporal and unseen-project generalization
          is substantially weaker than random evaluation.
        - Availability of shipment weight at the intended
          prediction point has not been established.
        - Risk scores are heuristic investigation
          priorities, not calibrated probabilities.
        - Positive deviations include model error and
          are not verified financial savings.
        - Evaluation scenarios overlap; their monetary
          totals must not be added together.
        - SHAP explains model behavior, not causality.
        - Analytical pages display precomputed reports.
          The Shipment Cost Workspace performs live inference
          using an existing historical model.
        """
    )

st.divider()

st.caption(
    "Global Shipment Cost & Risk Intelligence | "
    "Audited research prototype | "
    "Python · XGBoost · Scikit-learn · "
    "TreeSHAP · Streamlit"
)
