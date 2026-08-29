import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Shipment Cost Decision Intelligence",
    page_icon="🚚",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 48px;
        font-weight: 800;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 20px;
        color: #B8B8B8;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 32px;
        font-weight: 700;
        margin-top: 30px;
        margin-bottom: 20px;
    }

    .insight-box {
        background-color: #1E293B;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #38BDF8;
        margin-bottom: 15px;
    }


    /* =========================================================
   FILTER MULTISELECT - PREMIUM DARK BLUE STYLE
   ========================================================= */

/* Selected filter chips */
[data-baseweb="tag"] {
    background-color: #223142 !important;
    border: 1px solid #31536F !important;
    border-radius: 10px !important;
}

/* Text inside selected chips */
[data-baseweb="tag"] span {
    color: #D6E2EC !important;
    font-weight: 500 !important;
}

/* Remove / X icon */
[data-baseweb="tag"] svg {
    fill: #AFC3D4 !important;
}

/* Hover effect */
[data-baseweb="tag"]:hover {
    background-color: #2A3E52 !important;
    border-color: #4C7FA3 !important;
}

/* Multiselect input container */
[data-baseweb="select"] > div {
    background-color: #121A23 !important;
    border: 1px solid #263B4D !important;
    border-radius: 14px !important;
}

/* =========================================================
   COMPACT FILTER MULTISELECT
   ========================================================= */

/* Reduce overall multiselect height */
[data-baseweb="select"] > div {
    min-height: 48px !important;
    padding: 6px 10px !important;
}

/* Make selected chips more compact */
[data-baseweb="tag"] {
    margin: 3px !important;
    padding: 3px 8px !important;
}

/* Reduce spacing inside the value container */
[data-baseweb="select"] [class*="valueContainer"] {
    gap: 4px !important;
}

    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# LOAD DATA
# ============================================================

DATA_PATH = (
    Path(__file__).parent
    / "data"
    / "shipment_decision_data.csv"
)


@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip()

    return df

priority_levels = [
    "Low Priority",
    "Medium Priority",
    "High Priority",
    "Critical Priority"
]


try:
    df = load_data()

except FileNotFoundError:

    st.error("Dashboard dataset not found.")

    st.write("Expected file location:")

    st.code(
        "dashboard/data/shipment_decision_dashboard.csv"
    )

    st.stop()

# ============================================================
# CREATE DECISION PRIORITY
# ============================================================

# Clean column names
df.columns = df.columns.str.strip()

# Convert Actual Logistics Cost to numeric
df["Actual Logistics Cost (USD)"] = pd.to_numeric(
    df["Actual Logistics Cost (USD)"],
    errors="coerce"
)

# Calculate quartiles
q1 = df["Actual Logistics Cost (USD)"].quantile(0.25)
q2 = df["Actual Logistics Cost (USD)"].quantile(0.50)
q3 = df["Actual Logistics Cost (USD)"].quantile(0.75)


def assign_priority(cost):

    if pd.isna(cost):
        return "Unknown"

    elif cost <= q1:
        return "Low Priority"

    elif cost <= q2:
        return "Medium Priority"

    elif cost <= q3:
        return "High Priority"

    else:
        return "Critical Priority"


# Create Decision Priority column
df["Decision Priority Level"] = df["Actual Logistics Cost (USD)"].apply(assign_priority)

# ============================================================
# DATA PREPARATION
# ============================================================

numeric_columns = [
    "Weight Numeric",
    "Line Item Quantity",
    "Line Item Value",
    "Actual Logistics Cost (USD)",
    "Predicted Logistics Cost (USD)",
    "Prediction Error (USD)",
    "Absolute Error (USD)",
    "Positive Cost Deviation (USD)",
    "Actual Cost per KG",
    "Predicted Cost per KG",
    "Robust Decision Priority Score"
]

for column in numeric_columns:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.header("⚙️ Decision Filters")

st.sidebar.markdown(
    "Filter the shipment portfolio to investigate specific risk areas."
)

# Country Filter
selected_countries = st.sidebar.multiselect(
    "🌍 Country",
    options=sorted(df["Country"].unique()),
    default=[]
)

# Shipment Mode Filter
selected_modes = st.sidebar.multiselect(
    "🚢 Shipment Mode",
    options=sorted(df["Shipment Mode"].dropna().astype(str).unique()),
    default=[]
)

selected_priorities = st.sidebar.multiselect(
    "🎯 Decision Priority",
    options=sorted(df["Decision Priority Level"].dropna().astype(str).unique()),
    default=[]
)

# ============================================================
# APPLY FILTERS
# ============================================================

filtered_df = df.copy()

# Filter by Country only if selected
if selected_countries:
    filtered_df = filtered_df[
        filtered_df["Country"].isin(selected_countries)
    ]

# Filter by Shipment Mode only if selected
if selected_modes:
    filtered_df = filtered_df[
        filtered_df["Shipment Mode"].isin(selected_modes)
    ]

# Filter by Decision Priority only if selected
if selected_priorities:
    filtered_df = filtered_df[
        filtered_df["Decision Priority"].isin(selected_priorities)
    ]

# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🚚 Shipment Cost Decision Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Predicting logistics costs, detecting inefficient shipments,
    and prioritizing shipments requiring investigation.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# EXECUTIVE DECISION OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">📊 Executive Decision Overview</div>',
    unsafe_allow_html=True
)


total_shipments = len(filtered_df)

critical_shipments = len(
    filtered_df[
        filtered_df["Decision Priority Level"]
        == "Critical Priority"
    ]
)

high_priority_shipments = len(
    filtered_df[
        filtered_df["Decision Priority Level"]
        == "High Priority"
    ]
)

investigation_gap = (
    filtered_df[
        "Positive Cost Deviation (USD)"
    ].sum()
)


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Shipments",
    f"{total_shipments:,}"
)

col2.metric(
    "🔴 Critical Priority",
    f"{critical_shipments:,}"
)

col3.metric(
    "🟠 High Priority",
    f"{high_priority_shipments:,}"
)

col4.metric(
    "💰 Investigation Gap",
    f"${investigation_gap:,.0f}"
)


st.divider()


# ============================================================
# RISK & PRIORITY DISTRIBUTION
# ============================================================

st.markdown(
    '<div class="section-title">🎯 Shipment Risk & Decision Prioritization</div>',
    unsafe_allow_html=True
)


chart_col1, chart_col2 = st.columns(2)


# ------------------------------------------------------------
# PRIORITY DISTRIBUTION
# ------------------------------------------------------------

priority_counts = (
    filtered_df[
        "Decision Priority Level"
    ]
    .value_counts()
    .reindex(priority_levels)
    .fillna(0)
    .reset_index()
)

priority_counts.columns = [
    "Decision Priority",
    "Number of Shipments"
]


priority_colors = {
    "Low Priority": "#4C78A8",
    "Medium Priority": "#F2C300",
    "High Priority": "#F58518",
    "Critical Priority": "#E45756"
}


fig_priority = px.bar(
    priority_counts,
    x="Decision Priority",
    y="Number of Shipments",
    color="Decision Priority",
    text="Number of Shipments",
    color_discrete_map=priority_colors
)

fig_priority.update_layout(
    showlegend=False,
    template="plotly_dark",
    title="Shipment Decision Priority Distribution",
    xaxis_title="",
    yaxis_title="Number of Shipments",
    height=450
)

fig_priority.update_traces(
    textposition="outside"
)


chart_col1.plotly_chart(
    fig_priority,
    use_container_width=True
)


# ------------------------------------------------------------
# COST RISK DISTRIBUTION
# ------------------------------------------------------------

risk_counts = (
    filtered_df[
        "Cost Risk Category"
    ]
    .value_counts()
    .reset_index()
)

risk_counts.columns = [
    "Cost Risk Category",
    "Number of Shipments"
]


risk_colors = {
    "Normal": "#3FBF7F",
    "Cost Inefficient": "#F5A623",
    "High Cost Shipment": "#F58518",
    "Critical: High Cost + Inefficient": "#E45756"
}


fig_risk = px.pie(
    risk_counts,
    names="Cost Risk Category",
    values="Number of Shipments",
    hole=0.45,
    color="Cost Risk Category",
    color_discrete_map=risk_colors
)

fig_risk.update_layout(
    template="plotly_dark",
    title="Cost Risk Category Distribution",
    height=450
)


chart_col2.plotly_chart(
    fig_risk,
    use_container_width=True
)


st.divider()


# ============================================================
# PRIORITY INVESTIGATION TABLE
# ============================================================

st.markdown(
    '<div class="section-title">🚨 Priority Investigation Center</div>',
    unsafe_allow_html=True
)

st.write(
    "Shipments ranked by decision priority and potential logistics cost deviation."
)


priority_rank = {
    "Critical Priority": 4,
    "High Priority": 3,
    "Medium Priority": 2,
    "Low Priority": 1
}


investigation_df = filtered_df.copy()

investigation_df["Priority Rank"] = (
    investigation_df[
        "Decision Priority Level"
    ].map(priority_rank)
)


investigation_df = investigation_df.sort_values(
    by=[
        "Priority Rank",
        "Robust Decision Priority Score",
        "Positive Cost Deviation (USD)"
    ],
    ascending=[
        False,
        False,
        False
    ]
)


table_columns = [
    "Shipment ID",
    "Country",
    "Shipment Mode",
    "Product Group",
    "Weight Numeric",
    "Actual Logistics Cost (USD)",
    "Predicted Logistics Cost (USD)",
    "Positive Cost Deviation (USD)",
    "Cost Risk Category",
    "Robust Decision Priority Score",
    "Decision Priority Level"
]


available_table_columns = [
    column
    for column in table_columns
    if column in investigation_df.columns
]


st.dataframe(
    investigation_df[
        available_table_columns
    ],
    use_container_width=True,
    height=500
)


st.divider()


# ============================================================
# GEOGRAPHICAL & OPERATIONAL RISK ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-title">🌍 Geographic & Operational Risk Analysis</div>',
    unsafe_allow_html=True
)


analysis_col1, analysis_col2 = st.columns(2)


# ------------------------------------------------------------
# COUNTRY ANALYSIS
# ------------------------------------------------------------

country_analysis = (
    filtered_df
    .groupby("Country")
    .agg(
        Shipments=(
            "Shipment ID",
            "count"
        ),
        Investigation_Gap=(
            "Positive Cost Deviation (USD)",
            "sum"
        )
    )
    .reset_index()
)


country_analysis = country_analysis.sort_values(
    "Investigation_Gap",
    ascending=False
).head(10)


fig_country = px.bar(
    country_analysis,
    x="Investigation_Gap",
    y="Country",
    orientation="h",
    text="Investigation_Gap",
    title="Top Countries by Investigation Gap"
)

fig_country.update_layout(
    template="plotly_dark",
    height=500,
    xaxis_title="Positive Cost Deviation (USD)",
    yaxis_title=""
)

fig_country.update_traces(
    texttemplate="$%{text:,.0f}",
    textposition="outside"
)


analysis_col1.plotly_chart(
    fig_country,
    use_container_width=True
)


# ------------------------------------------------------------
# SHIPMENT MODE ANALYSIS
# ------------------------------------------------------------

mode_analysis = (
    filtered_df
    .groupby("Shipment Mode")
    .agg(
        Shipments=(
            "Shipment ID",
            "count"
        ),
        Investigation_Gap=(
            "Positive Cost Deviation (USD)",
            "sum"
        ),
        Average_Actual_Cost=(
            "Actual Logistics Cost (USD)",
            "mean"
        )
    )
    .reset_index()
)


fig_mode = px.bar(
    mode_analysis,
    x="Shipment Mode",
    y="Investigation_Gap",
    color="Shipment Mode",
    text="Investigation_Gap",
    title="Investigation Gap by Shipment Mode"
)

fig_mode.update_layout(
    template="plotly_dark",
    showlegend=False,
    height=500,
    xaxis_title="Shipment Mode",
    yaxis_title="Positive Cost Deviation (USD)"
)

fig_mode.update_traces(
    texttemplate="$%{text:,.0f}",
    textposition="outside"
)


analysis_col2.plotly_chart(
    fig_mode,
    use_container_width=True
)


st.divider()


# ============================================================
# ACTUAL VS PREDICTED COST
# ============================================================

st.markdown(
    '<div class="section-title">📈 Actual vs Predicted Logistics Cost</div>',
    unsafe_allow_html=True
)


scatter_df = filtered_df.dropna(
    subset=[
        "Actual Logistics Cost (USD)",
        "Predicted Logistics Cost (USD)"
    ]
)


fig_scatter = px.scatter(
    scatter_df,
    x="Actual Logistics Cost (USD)",
    y="Predicted Logistics Cost (USD)",
    color="Decision Priority Level",
    hover_data=[
        "Shipment ID",
        "Country",
        "Shipment Mode"
    ],
    title="Model Prediction vs Actual Logistics Cost"
)


max_cost = max(
    scatter_df[
        "Actual Logistics Cost (USD)"
    ].max(),

    scatter_df[
        "Predicted Logistics Cost (USD)"
    ].max()
)


fig_scatter.add_trace(

    go.Scatter(

        x=[0, max_cost],

        y=[0, max_cost],

        mode="lines",

        name="Perfect Prediction",

        line=dict(
            dash="dash"
        )

    )

)


fig_scatter.update_layout(
    template="plotly_dark",
    height=600
)


st.plotly_chart(
    fig_scatter,
    use_container_width=True
)


st.caption(
    "Shipments above the diagonal line have higher predicted costs than actual costs. "
    "Shipments below the line have actual costs exceeding model predictions."
)


st.divider()


# ============================================================
# TOP COST DEVIATION SHIPMENTS
# ============================================================

st.markdown(
    '<div class="section-title">🔥 Top Cost Deviation Shipments</div>',
    unsafe_allow_html=True
)


top_deviation_df = (
    filtered_df
    .sort_values(
        "Positive Cost Deviation (USD)",
        ascending=False
    )
    .head(15)
)


fig_deviation = px.bar(
    top_deviation_df,
    x="Shipment ID",
    y="Positive Cost Deviation (USD)",
    color="Decision Priority Level",
    hover_data=[
        "Country",
        "Shipment Mode",
        "Actual Logistics Cost (USD)",
        "Predicted Logistics Cost (USD)"
    ],
    title="Top 15 Shipments Requiring Cost Investigation"
)


fig_deviation.update_layout(
    template="plotly_dark",
    height=600,
    xaxis_title="Shipment ID",
    yaxis_title="Positive Cost Deviation (USD)"
)


st.plotly_chart(
    fig_deviation,
    use_container_width=True
)


st.divider()


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.markdown(
    '<div class="section-title">🧠 Predictive Model Performance</div>',
    unsafe_allow_html=True
)


MODEL_R2 = 0.7236
MODEL_MAE = 3618.26
MODEL_RMSE = 7581.42


model_col1, model_col2, model_col3 = st.columns(3)


model_col1.metric(
    "Model R² Score",
    f"{MODEL_R2:.4f}"
)

model_col2.metric(
    "Model MAE",
    f"${MODEL_MAE:,.0f}"
)

model_col3.metric(
    "Model RMSE",
    f"${MODEL_RMSE:,.0f}"
)


st.info(
    """
    The predictive model explains approximately 72% of the variation in logistics cost.
    Prediction outputs are not treated as final decisions—instead, they are integrated
    into a risk-based prioritization framework to identify shipments requiring investigation.
    """
)


st.divider()


# ============================================================
# DECISION INTELLIGENCE INSIGHTS
# ============================================================

st.markdown(
    '<div class="section-title">💡 Decision Intelligence Recommendations</div>',
    unsafe_allow_html=True
)


if total_shipments > 0:

    critical_pct = (
        critical_shipments
        / total_shipments
        * 100
    )

    high_pct = (
        high_priority_shipments
        / total_shipments
        * 100
    )

else:

    critical_pct = 0
    high_pct = 0


top_country = (
    country_analysis.iloc[0]["Country"]
    if len(country_analysis) > 0
    else "N/A"
)


top_country_gap = (
    country_analysis.iloc[0]["Investigation_Gap"]
    if len(country_analysis) > 0
    else 0
)


recommendation_col1, recommendation_col2 = st.columns(2)


with recommendation_col1:

    st.markdown(
        f"""
        <div class="insight-box">

        <h3>🚨 Immediate Investigation</h3>

        <p>
        <b>{critical_shipments:,} shipments</b> are classified as
        Critical Priority, representing approximately
        <b>{critical_pct:.1f}%</b> of the filtered shipment portfolio.

        These shipments should receive immediate operational investigation.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


with recommendation_col2:

    st.markdown(
        f"""
        <div class="insight-box">

        <h3>💰 Cost Recovery Opportunity</h3>

        <p>
        The filtered portfolio contains approximately
        <b>${investigation_gap:,.0f}</b> in positive logistics cost deviation.

        This represents the primary opportunity area for shipment-level
        cost investigation and operational improvement.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


recommendation_col3, recommendation_col4 = st.columns(2)


with recommendation_col3:

    st.markdown(
        f"""
        <div class="insight-box">

        <h3>🌍 Geographic Focus</h3>

        <p>
        <b>{top_country}</b> currently represents the highest investigation
        gap among the filtered countries.

        Decision-makers should investigate country-specific logistics,
        routing, supplier, and operational factors.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


with recommendation_col4:

    st.markdown(
        f"""
        <div class="insight-box">

        <h3>🎯 Resource Prioritization</h3>

        <p>
        Instead of investigating all shipments equally, operational teams
        should prioritize the
        <b>{critical_shipments + high_priority_shipments:,}</b>
        High and Critical Priority shipments first.

        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    """
    Shipment Cost Decision Intelligence System |
    Machine Learning + Cost Risk Detection + Decision Prioritization
    """
)