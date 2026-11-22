# Global Logistics Shipment Cost Decision Intelligence System

An end-to-end logistics analytics and decision-support system that combines machine learning, cost deviation analysis, and risk-based prioritization to improve shipment cost visibility and operational decision-making.

## Overview

The project uses historical global shipment data to predict logistics costs, identify shipments with unusually high positive cost deviations, and prioritize cases for operational investigation.

It integrates an XGBoost regression pipeline with explainable AI techniques and an interactive Streamlit dashboard, providing both predictive insights and actionable decision support.

The project is also being extended into a modular, software-engineered application with backend APIs and database integration.

## 🎯 Problem Statement

Global logistics operations involve multiple countries, vendors, manufacturing sites, shipment modes, and product categories. As a result, transportation and logistics costs can vary significantly across shipments.

Without a reliable way to estimate expected shipment costs, it becomes difficult for organizations to:

- 📦 Estimate logistics costs before or during shipment planning.
- 💰 Identify shipments with unusually high logistics costs.
- 🔍 Detect significant differences between actual and predicted shipment costs.
- ⚠️ Prioritize high-risk shipments that require operational investigation.
- 📊 Make data-driven decisions to improve cost visibility and logistics efficiency.

Traditional cost monitoring often focuses on historical expenditure and aggregate reports. However, these approaches may not provide sufficient shipment-level insights to identify which shipments deserve immediate attention.

### 💡 Project Objective

This project aims to develop a machine learning-driven decision-support system that:

1. Predicts expected logistics costs using historical shipment information.
2. Compares predicted costs with actual logistics costs to identify positive cost deviations.
3. Classifies shipments based on cost-related risk indicators.
4. Assigns decision priorities to help focus investigation efforts.
5. Provides an interactive dashboard for exploring shipment performance and operational risks.

The ultimate goal is to move beyond cost prediction and transform shipment-level data into actionable insights that support better logistics cost monitoring and investigation.

## 📊 Dataset Description

The project uses the **SCMS Delivery History Dataset**, which contains historical shipment and delivery information from global supply chain operations.

The dataset provides shipment-level information covering logistics costs, shipment characteristics, vendors, manufacturing sites, product categories, and delivery-related attributes.

### 📁 Dataset Overview

| Description | Details |
|---|---|
| Dataset | SCMS Delivery History Dataset |
| Original records | 10,324 |
| Records used for modelling | 5,992 |
| Prediction target | Total Logistics Cost (USD) |
| Problem type | Supervised Machine Learning |
| ML task | Regression |

### 🔍 Key Information Available

The dataset contains several categories of information:

- 🌍 **Geographical information:** Country associated with each shipment.
- 🚚 **Logistics information:** Shipment mode and fulfilment details.
- 🏭 **Supplier information:** Vendor and manufacturing site.
- 📦 **Product information:** Product group and sub-classification.
- ⚖️ **Shipment characteristics:** Weight, line-item quantity, unit of measure, and pack price.
- 💰 **Financial information:** Line-item value, freight cost, and insurance-related information.
- 📅 **Time-related information:** Scheduled delivery dates and associated time attributes.

### 🎯 Target Variable

The primary prediction target is **Total Logistics Cost (USD)**.

The project uses shipment characteristics and operational attributes to estimate the expected logistics cost for an individual shipment.

### 🧹 Data Preparation

The original dataset contains 10,324 records. Following data cleaning, filtering, and preparation for modelling, 5,992 records were retained for the modelling workflow.

The prepared dataset was then used for feature engineering, exploratory data analysis, model development, and evaluation.

*Note: The original dataset size and final modelling dataset size are reported separately because data preparation changes the number of usable records.*

## 🧹 Data Preprocessing & Feature Engineering

Before training the machine learning model, the shipment dataset was cleaned and transformed into a structured format suitable for regression modelling.

The preprocessing workflow focused on preparing numerical and categorical variables, engineering additional features, and ensuring that the model could process different types of shipment information.

### 1. 🔢 Numerical Feature Engineering

Numerical variables were used to capture shipment size, quantity, and financial characteristics.

The project included features such as:

- Unit of Measure (Per Pack)
- Line Item Quantity
- Line Item Value
- Pack Price
- Unit Price
- Weight Numeric

To represent the scale of certain highly skewed numerical variables, logarithmic transformations were also introduced:

- Log Weight
- Log Line Item Value
- Log Line Item Quantity
- Log Pack Price
- Log Unit Price

These transformations help the model learn relationships across variables with substantially different numerical ranges.

### 2. 📅 Time-Based Feature Engineering

Scheduled shipment dates were used to derive additional temporal features:

- Scheduled Year
- Scheduled Month
- Scheduled Quarter

These features allow the model to capture potential time-related patterns in shipment costs.

### 3. 🏷️ Categorical Feature Preparation

Categorical variables were included to represent the operational and geographical context of each shipment.

The nine categorical features used in the V3 model were:

1. Country
2. Managed By
3. Fulfill Via
4. Vendor INCO Term
5. Shipment Mode
6. Product Group
7. Sub Classification
8. Vendor
9. Manufacturing Site

Categorical variables were transformed using **One-Hot Encoding**, allowing the model to work with non-numerical information.

### 4. ⚙️ Preprocessing Pipeline

A Scikit-learn `ColumnTransformer` was used to apply different preprocessing operations to numerical and categorical features.

- **Numerical features:** Missing-value imputation.
- **Categorical features:** Missing-value imputation followed by One-Hot Encoding.

This preprocessing was integrated into the machine learning pipeline, keeping feature transformation and model training together.

### 5. 📐 Final Feature Representation

The V3 model used:

| Feature Type | Number of Features |
|---|---:|
| Numerical | 14 |
| Categorical | 9 |
| **Total input features** | **23** |
| **Features after preprocessing** | **195** |

One-Hot Encoding expanded the categorical variables into multiple binary columns, resulting in a final transformed feature matrix containing 195 features.

The resulting feature representation was used as input to the XGBoost regression model.

### ⚠️ Important Modelling Consideration

Delivery Delay Days was not included in the V3 prediction feature set because it may only be known after a shipment has been delivered. Using information that becomes available after the prediction point could introduce data leakage.

The final feature set therefore focused on shipment and operational characteristics available for cost estimation.

## 📈 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the structure, distribution, and relationships within the prepared shipment dataset before developing the predictive model.

The analysis focused on identifying important patterns in shipment characteristics and understanding the factors associated with logistics costs.

### 1. 💰 Logistics Cost Distribution

The distribution of logistics costs was examined to understand the variation in shipment expenditure.

This analysis helps identify:

- Differences in cost across shipments.
- Potentially extreme cost observations.
- Whether the target variable has a highly skewed distribution.
- The need for suitable transformations during modelling.

### 2. ⚖️ Numerical Feature Analysis

Numerical variables were explored to understand their distributions and relationships with logistics costs.

Important variables included:

- Weight Numeric
- Line Item Quantity
- Line Item Value
- Pack Price
- Unit Price

The analysis helps assess how shipment size, quantity, and financial characteristics relate to the target variable.

### 3. 🚚 Categorical Feature Analysis

Categorical variables were examined to understand the operational composition of the dataset.

The analysis covered:

- Shipment Mode
- Country
- Product Group
- Sub Classification
- Vendor
- Manufacturing Site
- Fulfilment and vendor-related attributes

These variables provide operational context that may help explain differences in shipment costs.

### 4. 🔗 Feature Relationships

Relationships between numerical variables and logistics costs were explored to understand potential cost drivers.

Particular attention was given to shipment weight, quantity, and shipment value because these variables describe important aspects of shipment size and financial scale.

### 5. 🎯 Insights for Model Development

The EDA stage informed subsequent modelling decisions, including:

- Selecting relevant numerical and categorical input features.
- Applying logarithmic transformations to selected numerical variables.
- Using separate preprocessing strategies for numerical and categorical features.
- Developing a regression model to estimate shipment-level logistics costs.

EDA therefore served as the foundation for feature engineering and predictive model development.


## 🤖 Model Development

The objective of model development was to predict the **Total Logistics Cost (USD)** of individual shipments using their operational, geographical, numerical, and categorical characteristics.

A supervised machine learning regression approach was adopted.

### 1. 📂 Train-Test Split

The prepared modelling dataset contained 5,992 records.

It was divided into training and testing sets:

| Dataset | Records |
|---|---:|
| Training set | 4,793 |
| Testing set | 1,199 |
| **Total** | **5,992** |

The training set was used to fit the model, while the testing set was reserved for evaluating its predictive performance on unseen records.

### 2. 🧪 Model Development Progression

Multiple model versions were developed to improve predictive performance.

The development process progressed through three versions:

- **V1:** Initial XGBoost regression model.
- **V2:** Improved feature engineering and modelling configuration.
- **V3:** Refined feature set and preprocessing pipeline, selected as the final model.

A baseline model was also evaluated to establish a reference point for comparison.

### 3. ⚙️ Final Model — XGBoost Regressor

The final V3 model uses `XGBRegressor`, a gradient-boosted decision tree algorithm.

The model learns patterns from shipment characteristics by sequentially building decision trees, with each new tree helping reduce the errors made by the existing ensemble.

Key hyperparameters used in V3:

| Hyperparameter | Value |
|---|---:|
| `n_estimators` | 500 |
| `learning_rate` | 0.05 |
| `max_depth` | 6 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `objective` | `reg:squarederror` |
| `random_state` | 42 |

### 4. 📐 Target Transformation

The target variable was log-transformed during model training to help handle the skewed distribution of logistics costs.

The model's predictions were converted back to the original USD scale using the inverse transformation:

`np.expm1()`

This ensured that the final predictions and evaluation metrics could be interpreted in actual monetary units.

### 5. 🔗 Integrated Machine Learning Pipeline

The final V3 model was implemented using a Scikit-learn Pipeline.

It combined:

- Numerical and categorical preprocessing using `ColumnTransformer`.
- Missing-value imputation.
- One-Hot Encoding of categorical features.
- XGBoost regression.

This integrated approach ensured that the same preprocessing operations were applied consistently during training and prediction.

### 6. 🏆 Model Selection

V3 was selected as the final model based on its performance on the held-out test dataset.

The comparison of model performance is presented in the next section.

## 📊 Model Evaluation & Performance

The developed regression models were evaluated using three standard regression metrics:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted logistics costs.
- **Root Mean Squared Error (RMSE):** Measures prediction error while penalizing larger errors more heavily.
- **R² Score (Coefficient of Determination):** Measures how much of the variation in the target variable is explained by the model.

### 1. 📈 Model Performance Comparison

The following table compares the baseline model and three successive XGBoost model versions on the held-out test dataset.

| Model | MAE (USD) | RMSE (USD) | R² Score |
|---|---:|---:|---:|
| Baseline | $8,493.83 | $15,139.74 | -0.1022 |
| XGBoost V1 | $3,848.38 | $8,160.16 | 0.6798 |
| XGBoost V2 | $3,635.06 | $7,783.38 | 0.7087 |
| **XGBoost V3** | **$3,618.26** | **$7,581.42** | **0.7236** |

### 2. 🏆 Final Model Performance

The V3 XGBoost model achieved the following results:

| Evaluation Metric | V3 Performance |
|---|---:|
| Mean Absolute Error (MAE) | **$3,618.26** |
| Root Mean Squared Error (RMSE) | **$7,581.42** |
| R² Score | **0.7236** |

An R² score of 0.7236 indicates that the model explains approximately **72.36% of the variation** in shipment logistics costs within the test dataset.

The MAE indicates that the model's average absolute prediction error was approximately $3,618 per shipment.

### 3. 🔍 Model Improvement

The progression from V1 to V3 shows consistent improvement across the evaluation metrics:

- MAE decreased from $3,848.38 to $3,618.26.
- RMSE decreased from $8,160.16 to $7,581.42.
- R² increased from 0.6798 to 0.7236.

Compared with the baseline, V3 achieved substantially lower prediction errors and a positive R² score.

### 4. ✅ Final Model Selection

V3 was selected as the final model because it achieved the lowest MAE and RMSE and the highest R² score among the evaluated versions.

Its predictions provide the foundation for the subsequent cost deviation analysis, shipment risk classification, and investigation prioritization components.

## 🔍 Explainable AI (SHAP) Analysis

Although XGBoost provides strong predictive performance, understanding why a model produces a particular prediction is equally important for operational decision-making.

To improve model interpretability, **SHAP (SHapley Additive exPlanations)** was used to analyse the contribution of individual features to the model's predictions.

### 1. 🧠 SHAP Overview

SHAP is an explainable AI technique based on Shapley values from cooperative game theory.

It estimates how much each feature contributes to a model prediction relative to a baseline prediction.

In this project, SHAP was used to:

- Identify important shipment characteristics influencing predicted logistics costs.
- Understand the direction of feature contributions.
- Examine how numerical features influence model predictions.
- Support interpretation of the XGBoost model beyond its evaluation metrics.

### 2. ⚙️ SHAP Implementation

SHAP analysis was performed using the trained V3 XGBoost model.

The transformed test dataset contained:

- **1,199 test observations**
- **195 transformed features**

The analysis also examined the 14 numerical input features separately to understand their individual contributions.

### 3. 📊 SHAP Visualizations

The following visualizations were used to interpret model behaviour:

**Global SHAP Summary Plot**

Provides an overall view of feature importance and how feature values influence model predictions across the test dataset.

**Numerical SHAP Summary Plot**

Focuses on the contributions of numerical features, helping interpret their influence on predicted shipment costs.

**SHAP Dependence Plot — Weight**

Examines the relationship between shipment weight and its SHAP contribution, helping reveal nonlinear patterns in the model's learned behaviour.

### 4. 💡 Key Interpretability Findings

The SHAP analysis highlighted the following observations:

- **Weight:** A major contributor to predicted logistics cost, with evidence of nonlinear influence.
- **Line Item Quantity:** A secondary contributor to the model's predictions.

These findings help explain how shipment characteristics influence the model's estimated logistics costs.

### 5. 🎯 Business Relevance

SHAP improves the transparency of the predictive model by helping users understand which shipment characteristics contribute to individual predictions.

This supports more informed investigation of shipment costs and provides an interpretability layer for the overall decision-support system.

## 💰 Shipment Cost Deviation Analysis

After predicting logistics costs using the V3 XGBoost model, the next step was to compare predicted costs with actual shipment costs.

This analysis helps identify shipments where actual expenditure was higher than the model-estimated cost and provides a basis for further operational investigation.

### 1. 📐 Actual vs Predicted Cost

For every shipment in the test dataset, the actual logistics cost was compared with its predicted logistics cost.

The prediction residual was calculated as:

\[
\text{Residual} = \text{Actual Cost} - \text{Predicted Cost}
\]

The residual helps interpret the difference between actual and estimated expenditure:

- **Positive residual:** Actual logistics cost was higher than predicted.
- **Negative residual:** Actual logistics cost was lower than predicted.
- **Zero residual:** Actual and predicted costs were equal.

### 2. 💸 Positive Cost Deviation

To focus on shipments with higher-than-predicted expenditure, positive cost deviation was calculated as:

\[
\text{Positive Cost Deviation}
=
\max(0,\text{Actual Cost}-\text{Predicted Cost})
\]

This ensures that negative residuals do not offset positive deviations when aggregating potential cost discrepancies.

For example:

| Actual Cost | Predicted Cost | Positive Cost Deviation |
|---:|---:|---:|
| $15,000 | $12,000 | $3,000 |
| $9,000 | $11,000 | $0 |
| $20,000 | $20,000 | $0 |

### 3. 📊 Cost Deviation Analysis

The analysis was used to:

- Identify shipments with positive cost deviations.
- Quantify the difference between actual and predicted expenditure.
- Rank shipments by the magnitude of positive deviation.
- Identify shipments that may warrant further investigation.
- Provide cost-related insights for the decision-support dashboard.

The dashboard reports the aggregate positive cost deviation across the evaluated shipments as approximately **$3.08 million**.

This figure represents the sum of positive prediction residuals. It should not be interpreted as confirmed savings or recoverable financial losses.

### 4. 🎯 Business Interpretation

A positive cost deviation indicates that a shipment's actual logistics cost exceeded the model's estimate.

Such shipments can be flagged for further review to investigate possible contributing factors, including shipment characteristics, transportation mode, vendor, and manufacturing site.

The analysis provides an evidence-based starting point for investigation rather than assuming that every positive deviation represents avoidable expenditure.

## 🚦 Shipment Risk Classification & Decision Prioritization

After evaluating shipment costs and calculating positive cost deviations, a decision-support framework was developed to identify high-risk shipments and prioritize operational investigations.

The framework uses two complementary approaches: cost-based risk classification and a weighted decision-priority scoring system.

### 1. 📊 Cost Risk Classification

Two indicators were considered:

- **Actual Logistics Cost (USD):** Total logistics expenditure associated with a shipment.
- **Actual Cost per KG:** Logistics expenditure relative to shipment weight.

Actual cost per kilogram was calculated as:

\[
\text{Actual Cost per KG}
=
\frac{\text{Actual Logistics Cost}}{\text{Weight (KG)}}
\]

The 90th-percentile thresholds were calculated from the evaluated test shipments.

| Risk indicator | 90th-percentile threshold |
|---|---:|
| High Total Cost | $26,464.92 |
| High Cost per KG | $37.69 |

Shipments were classified into four categories:

| Risk category | Classification condition |
|---|---|
| Normal | Neither indicator exceeds its threshold |
| Cost Inefficient | High cost per KG, but not high total cost |
| High Cost Shipment | High total cost, but not high cost per KG |
| Critical: High Cost + Inefficient | Both indicators exceed their thresholds |

This classification helps distinguish between shipments with high overall expenditure and shipments with relatively high logistics expenditure per kilogram.

### 2. 🔴 Critical Shipment Identification

Shipments classified as **Critical: High Cost + Inefficient** were extracted for further operational review.

The analysis identified **8 critical shipments** in the evaluated test dataset.

For these shipments, the positive cost gap was calculated as:

\[
\text{Potential Cost Gap}
=
\max(0,\text{Actual Cost}-\text{Predicted Cost})
\]

Key findings:

| Investigation metric | Result |
|---|---:|
| Critical shipments | 8 |
| Total Potential Cost Gap | $202,144.27 |
| Average Potential Cost Gap per Critical Shipment | $25,268.03 |

These shipments were treated as high-priority investigation candidates because they combined high total logistics expenditure with high cost per kilogram.

### 3. ⚖️ Robust Decision Priority Score

Cost risk classification alone does not capture every shipment that may deserve investigation.

For example, a shipment might not fall into the critical cost category but could still have a substantial positive deviation from its predicted logistics cost.

To address this, a weighted decision-priority scoring system was developed using three dimensions:

1. **Cost Percentile (30%):** Relative position of actual logistics cost among evaluated shipments.
2. **Cost per KG Percentile (30%):** Relative position of actual cost per kilogram.
3. **Deviation Percentile (40%):** Relative position of positive cost deviation.

The robust decision-priority score was calculated as:

\[
\begin{aligned}
\text{Priority Score} ={}&
0.30 \times \text{Cost Percentile}\\
&+ 0.30 \times \text{Cost per KG Percentile}\\
&+ 0.40 \times \text{Deviation Percentile}
\end{aligned}
\]

Each component was calculated using percentile ranks, allowing the three dimensions to contribute on a comparable scale.

The higher weight assigned to deviation reflects the importance of identifying shipments whose actual costs substantially exceed model predictions.

### 4. 🎯 Decision Priority Levels

The resulting score was converted into four investigation-priority levels:

| Priority level | Score condition |
|---|---|
| Critical Priority | Score ≥ 0.90 |
| High Priority | 0.75 ≤ Score < 0.90 |
| Medium Priority | 0.50 ≤ Score < 0.75 |
| Low Priority | Score < 0.50 |

The resulting distribution across 1,199 evaluated shipments was:

| Decision priority | Number of shipments |
|---|---:|
| Critical Priority | 29 |
| High Priority | 136 |
| Medium Priority | 418 |
| Low Priority | 616 |
| **Total** | **1,199** |

Therefore, **165 shipments were assigned High or Critical Priority** for closer review.

### 5. 💡 Business Interpretation

The two approaches serve different purposes:

- **Cost Risk Classification** identifies shipments with high total expenditure and/or high expenditure per kilogram.
- **Decision Prioritization** ranks shipments by combining cost, cost efficiency, and positive cost deviation.

Together, they help decision-makers move beyond simply predicting logistics costs and focus on which shipments should be investigated first.

The resulting priority levels provide a structured way to allocate operational review effort. They are decision-support indicators, not proof of avoidable expenditure or confirmed financial savings.

## 📊 Interactive Decision Intelligence Dashboard

To make the analytical results accessible to business users, an interactive dashboard was developed using **Streamlit** and **Plotly**.

The dashboard consolidates shipment-level predictions, cost deviations, risk classifications, and investigation priorities into a unified decision-support interface.

### 1. 🧭 Executive Decision Overview

The executive overview provides a high-level summary of the logistics cost analysis and model performance.

Key indicators include:

- Model R² score.
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Number of critical cost-risk shipments.
- Critical investigation cost gap.
- Number of Critical Priority shipments.
- Number of High Priority shipments.

These indicators help users understand both predictive performance and the operational investigation workload.

### 2. 🚦 Shipment Risk & Decision Prioritization

This section presents the distribution of shipments across the four cost-risk categories and four decision-priority levels.

Users can examine:

- Normal shipments.
- Cost Inefficient shipments.
- High Cost Shipments.
- Critical: High Cost + Inefficient shipments.
- Low, Medium, High, and Critical decision priorities.

This provides a quick view of where shipment-cost risks and investigation priorities are concentrated.

### 3. 🔍 Priority Investigation Center

The investigation center focuses on shipments that deserve closer operational attention.

It supports the review of:

- Shipment country and transportation mode.
- Actual and predicted logistics costs.
- Positive cost deviation.
- Actual cost per kilogram.
- Cost-risk category.
- Robust decision-priority score.

The objective is to help users identify and inspect high-priority shipments rather than manually reviewing the entire dataset.

### 4. 🌍 Geographic & Operational Risk Analysis

This section explores how shipment costs and risk indicators vary across operational dimensions.

The analysis includes:

- Country.
- Shipment Mode.
- Product Group.
- Sub Classification.
- Vendor.
- Manufacturing Site.

These dimensions provide business context for investigating differences in logistics expenditure and shipment-level risk.

### 5. 📈 Actual vs Predicted Logistics Cost

This section compares actual logistics expenditure with the model's predicted expenditure.

It helps users examine:

- How closely predictions follow actual shipment costs.
- The distribution of prediction errors.
- Shipments with large differences between actual and predicted costs.

This connects the predictive modelling results with the cost-deviation analysis.

### 6. 💸 Top Cost Deviation Shipments

Shipments are examined and ranked by positive cost deviation.

This allows users to identify cases where actual logistics expenditure substantially exceeded the model estimate and focus investigation efforts on the largest deviations.

These values are investigation signals, not confirmed recoverable savings.

### 7. 🤖 Predictive Model Performance

The dashboard also presents the performance of the selected XGBoost model using:

- MAE.
- RMSE.
- R².

This keeps model performance visible alongside the operational decision metrics.

### 8. 💡 Decision Intelligence Recommendations

The final section translates analytical findings into possible operational actions.

Examples include:

- Investigating shipments with high positive cost deviations.
- Reviewing shipments classified as both high-cost and cost-inefficient.
- Examining transportation modes and vendors associated with elevated costs.
- Prioritizing Critical and High Priority shipments for further review.
- Using shipment-level cost comparisons to support future logistics planning.

### 9. 🎛️ Interactive Filtering

The dashboard includes sidebar filters that allow users to narrow the analysis by:

- Country.
- Shipment Mode.
- Decision Priority Level.

This makes it possible to explore specific operational segments without losing the overall decision-support context.

### Technology Stack

| Component | Technology |
|---|---|
| Dashboard framework | Streamlit |
| Interactive visualizations | Plotly |
| Data processing | Pandas, NumPy |
| Predictive model | XGBoost |
| Model explainability | SHAP |
| Dashboard data source | CSV |

The dashboard transforms the project's machine-learning outputs into an accessible analytical interface, helping users move from cost prediction to shipment-level investigation and operational decision support.

## 🏗️ System Workflow & Project Architecture

The Global Logistics Shipment Cost Decision Intelligence System follows an end-to-end analytical workflow that combines data processing, machine learning, explainability, cost-risk assessment, and interactive visualization.

### 1. 🔄 End-to-End Workflow

The current analytical workflow can be represented as follows:

```text
          SCMS Delivery History Dataset
                       |
                       ▼
              Data Understanding
                       |
                       ▼
               Data Preprocessing
                       |
                       ▼
             Feature Engineering
                       |
                       ▼
           Exploratory Data Analysis
                       |
                       ▼
             Train-Test Splitting
                       |
                       ▼
           XGBoost Cost Prediction
                       |
                       ▼
             Model Evaluation
                       |
                       ▼
                SHAP Analysis
                       |
                       ▼
         Actual vs Predicted Comparison
                       |
                       ▼
          Positive Cost Deviation
                       |
                       ▼
          Shipment Risk Classification
                       |
                       ▼
          Decision Priority Scoring
                       |
                       ▼
          Dashboard Dataset Export
                       |
                       ▼
          Streamlit Decision Dashboard
```

### 2. 🧩 Major System Components

| Component | Responsibility |
|---|---|
| Data Layer | Stores and provides the historical shipment dataset |
| Preprocessing Layer | Handles missing values, categorical variables, and numerical features |
| Feature Engineering Layer | Creates transformed and time-based model features |
| Machine Learning Layer | Trains and evaluates the XGBoost regression model |
| Explainability Layer | Uses SHAP to interpret model predictions |
| Cost Analysis Layer | Compares actual and predicted shipment costs |
| Decision Intelligence Layer | Classifies cost risk and assigns investigation priorities |
| Presentation Layer | Displays analytical results through the Streamlit dashboard |

### 3. 📁 Current Repository Structure

The existing repository is organized around the analytical implementation:

```text
shipment-cost-prediction-xgboost/
│
├── data/
│   └── SCMS_Delivery_History_Dataset.csv
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── dashboard/
│   ├── app.py
│   └── data/
│       └── shipment_decision_data.csv
│
├── images/
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

The notebook contains the analytical workflow, while the dashboard application presents the exported shipment-level decision data.

### 4. 🔌 Data Flow Between Components

The system passes information through several stages:

**Stage 1 — Historical Data**

The SCMS dataset provides shipment, vendor, manufacturing, product, transportation, and cost information.

**Stage 2 — Machine Learning Pipeline**

The processed shipment features are passed through the preprocessing pipeline and the trained XGBoost model to estimate logistics costs.

**Stage 3 — Decision Intelligence**

Predicted costs are compared with actual costs. The resulting deviations are combined with cost and cost-efficiency indicators to classify shipment risk and assign decision priorities.

**Stage 4 — Dashboard Integration**

The evaluated shipment records and decision metrics are exported into a structured CSV file. The Streamlit application reads this file to display KPIs, shipment comparisons, risk distributions, and investigation candidates.

### 5. 🚀 Planned Software Engineering Extension

The existing project is being extended beyond its notebook-and-dashboard implementation into a modular backend application.

The proposed future architecture is:

```text
              Client / User
                    |
                    ▼
                FastAPI
                    |
                    ▼
             Service Layer
              /         \
             ▼           ▼
      ML Prediction   Decision Engine
          Service       Services
             \           /
              ▼         ▼
                Database
              PostgreSQL
```

The planned extension includes:

- **FastAPI:** Expose shipment, prediction, and decision-support functionality through REST APIs.
- **PostgreSQL:** Persist shipment records, model predictions, and investigation results.
- **SQLAlchemy:** Manage database operations and relationships.
- **Pytest:** Test API endpoints and business logic.
- **Docker:** Package the application and its dependencies for consistent execution.

These are planned engineering components, not part of the currently completed analytical implementation.

### 6. 🎯 Overall Design Objective

The architecture is designed to evolve from a machine-learning analytics project into a maintainable software application.

The analytical foundation remains the core of the system: predicting logistics costs, understanding model behaviour, identifying cost deviations, and prioritizing shipments for operational investigation.

The backend extension will make these capabilities reusable through APIs and persistent data storage.

## 🛠️ Technology Stack & Tools Used

The project uses Python-based data science and machine learning tools to build the shipment cost prediction pipeline, perform explainability analysis, and develop an interactive decision-support dashboard.

### 1. 🐍 Programming Language

| Technology | Purpose |
|---|---|
| Python | Core programming language for data processing, machine learning, analysis, and dashboard development |

### 2. 📊 Data Processing & Numerical Computing

| Technology | Purpose |
|---|---|
| Pandas | Dataset loading, manipulation, cleaning, and analysis |
| NumPy | Numerical computations, transformations, and array operations |

### 3. 🤖 Machine Learning

| Technology | Purpose |
|---|---|
| Scikit-learn | Data preprocessing, feature transformation, train-test splitting, and model evaluation |
| XGBoost | Gradient-boosted regression model for logistics cost prediction |

### 4. 🔍 Explainable AI

| Technology | Purpose |
|---|---|
| SHAP | Interpreting feature contributions and understanding model predictions |

### 5. 📈 Visualization & Dashboard

| Technology | Purpose |
|---|---|
| Matplotlib | Analytical visualizations |
| Seaborn | Exploratory data analysis visualizations |
| Plotly | Interactive charts and dashboard visualizations |
| Streamlit | Interactive decision-support dashboard |

### 6. 💻 Development Environment & Version Control

| Technology | Purpose |
|---|---|
| Jupyter Notebook | Exploratory analysis, experimentation, and model development |
| VS Code | Code editing and project development |
| Git | Version control |
| GitHub | Source code management and project hosting |

### 7. 🚀 Planned Backend Technologies

The following technologies are intended for the next stage of software engineering development:

| Technology | Planned Purpose |
|---|---|
| FastAPI | REST API development |
| PostgreSQL | Relational database for persistent storage |
| SQLAlchemy | Database interaction and ORM |
| Pytest | Automated testing |
| Docker | Application containerization |

*Note: The backend technologies above represent planned extensions and are not part of the currently completed analytical implementation.*

## 📈 Key Results & Business Impact

The project combines predictive modelling with shipment-level risk assessment to provide actionable visibility into global logistics costs.

### 1. 🤖 Machine Learning Performance

The final XGBoost model (V3) achieved the following results on the held-out test dataset:

| Evaluation Metric | Baseline | V3 XGBoost |
|---|---:|---:|
| MAE | $8,493.83 | **$3,618.26** |
| RMSE | $15,139.74 | **$7,581.42** |
| R² Score | -0.1022 | **0.7236** |

**Key observations:**
- Reduced prediction error substantially compared with the baseline.
- Achieved an R² score of 0.7236, explaining approximately 72.36% of the variation in the test-set target values.
- Selected V3 as the final model based on its overall evaluation performance.

### 2. 🚨 Shipment Risk Assessment

The system evaluates shipment cost and cost per kilogram using the respective 90th-percentile thresholds.

| Risk Category | Number of Shipments |
|---|---:|
| Normal | 967 |
| Cost Inefficient | 112 |
| High Cost Shipment | 112 |
| Critical | 8 |

**Key findings:**
- Identified 8 shipments that exceeded both high total-cost and high cost-per-kg thresholds.
- These shipments represent a focused group for further operational investigation.
- The combined positive cost deviation for these 8 shipments was approximately **$202,144.27**.

### 3. 🎯 Decision Priority Distribution

A robust decision-priority score combines three indicators:

- Cost percentile: 30%
- Cost-per-kg percentile: 30%
- Positive cost-deviation percentile: 40%

The resulting priority distribution is:

| Decision Priority | Shipments |
|---|---:|
| Critical | 29 |
| High | 136 |
| Medium | 418 |
| Low | 616 |
| **Total** | **1,199** |

A total of **165 shipments** fall into the High or Critical decision-priority categories, providing a more focused investigation queue.

*Note: The 29 Critical-priority shipments are not the same as the 8 Critical cost-risk shipments. These classifications use different decision criteria.*

### 4. 💰 Cost Deviation Insights

The system compares actual logistics costs against model-predicted costs to identify positive cost deviations.

- Total Positive Cost Deviation across the evaluated shipments: approximately **$3.08 million**.
- Positive deviation represents the amount by which actual cost exceeded predicted cost.
- The 8 Critical cost-risk shipments had a combined positive cost deviation of approximately **$202,144.27**.

These figures represent analytical investigation signals, not confirmed financial losses or realized savings. Further operational validation is required to determine whether any deviation is avoidable.

### 5. 🔍 Explainability Insights

SHAP analysis provides visibility into how individual features influence model predictions.

Key observations include:

- Shipment weight emerged as an important contributor to model predictions.
- Weight exhibited nonlinear relationships with predicted logistics cost.
- Line Item Quantity also contributed to prediction behaviour, although it was a weaker secondary driver in the numerical feature analysis.

This helps make model outputs more interpretable and supports further investigation of shipment cost drivers.

### 6. 🏢 Operational Decision Support

The interactive dashboard brings together predictive and operational insights to support:

- Identification of shipments with unusually high actual costs.
- Prioritization of shipments requiring investigation.
- Comparison of actual and predicted logistics costs.
- Analysis of cost patterns across countries, shipment modes, vendors, and product categories.
- Review of model performance and feature contributions.

### 7. 🎯 Overall Project Outcome

The project demonstrates how machine learning can be integrated with explainable AI and rule-based decision logic to move beyond cost prediction toward structured operational investigation.

Rather than treating every shipment equally, the system provides a ranked view of potential cost concerns, helping analysts focus their attention on shipments that may require closer examination.

## ⚠️ Limitations & Future Improvements

Although the system provides an integrated approach to logistics cost prediction and shipment risk prioritization, several limitations remain. These areas offer opportunities for further development.

### 1. 📊 Dataset Limitations

**Current limitations:**
- The model is developed using historical shipment records from the SCMS Delivery History Dataset.
- The available dataset may not capture every factor influencing real-world logistics costs.
- Changes in transportation rates, fuel prices, market conditions, and operational policies may affect future cost patterns.

**Future improvements:**
- Integrate more recent shipment records.
- Incorporate external variables such as fuel prices, distance, market rates, and transportation conditions where reliable data is available.
- Evaluate model performance on newly collected shipment data.

### 2. 🤖 Machine Learning Improvements

**Current limitations:**
- The current model uses a fixed XGBoost configuration.
- Prediction performance may vary across different countries, vendors, shipment modes, and product categories.
- The model's predictions are estimates and should not be treated as exact shipment costs.

**Future improvements:**
- Perform systematic hyperparameter optimization.
- Compare XGBoost with additional regression algorithms.
- Evaluate model performance across important shipment segments.
- Introduce prediction intervals or uncertainty estimation.
- Monitor model performance as new shipment data becomes available.

### 3. 🔍 Cost Deviation Analysis

**Current limitations:**
- Positive cost deviation is calculated by comparing actual shipment cost with predicted cost.
- A positive deviation does not automatically indicate an operational inefficiency or preventable expense.
- Model prediction errors can also contribute to the identified deviations.

**Future improvements:**
- Introduce formal statistical anomaly detection techniques.
- Investigate deviations using historical shipment benchmarks.
- Incorporate operational context before classifying a shipment as genuinely inefficient.
- Validate identified cost concerns with domain experts and operational teams.

### 4. 🎯 Decision Prioritization Improvements

**Current limitations:**
- The current priority score uses predefined weights of 30%, 30%, and 40%.
- Priority thresholds are rule-based and may not represent every organization's investigation capacity or business objectives.
- A high-priority shipment requires investigation rather than automatic corrective action.

**Future improvements:**
- Evaluate alternative weighting strategies.
- Incorporate business impact and investigation costs.
- Introduce configurable priority thresholds.
- Develop feedback mechanisms to improve prioritization using historical investigation outcomes.

### 5. 🏗️ Software Architecture Improvements

**Current limitations:**
- The current analytical workflow is primarily implemented in a Jupyter Notebook.
- The Streamlit dashboard reads an exported CSV file.
- The system does not yet provide a fully integrated backend with persistent database storage and REST APIs.

**Future improvements:**
- Refactor notebook logic into reusable Python modules.
- Develop REST APIs using FastAPI.
- Integrate PostgreSQL for persistent shipment and prediction records.
- Use SQLAlchemy for database operations.
- Introduce automated testing using Pytest.
- Containerize the application using Docker.

### 6. 📈 Dashboard & Operational Improvements

**Current limitations:**
- The dashboard currently operates on an exported evaluation dataset.
- It does not yet provide a complete real-time shipment monitoring workflow.
- Investigation outcomes are not automatically fed back into the analytical pipeline.

**Future improvements:**
- Enable dynamic data ingestion.
- Introduce shipment-level investigation tracking.
- Add historical trend monitoring and periodic performance reports.
- Integrate feedback from completed investigations.
- Develop role-based access and operational reporting where required.

### 7. 🚀 Long-Term Vision

The long-term objective is to evolve the project into a complete logistics decision-support application.

The proposed direction is:

```text
Historical + New Shipment Data
             |
             ▼
      Automated Processing
             |
             ▼
      ML Cost Prediction
             |
             ▼
    Cost Deviation Analysis
             |
             ▼
    Risk & Priority Engine
             |
             ▼
       REST API Layer
             |
             ▼
       PostgreSQL Database
             |
             ▼
    Interactive Dashboard
             |
             ▼
     Operational Feedback
```

The goal is to create a system that not only predicts shipment costs but also helps logistics teams investigate cost deviations, monitor operational performance, and make more informed decisions.


## 🏁 Conclusion

The **Global Logistics Shipment Cost Decision Intelligence System** demonstrates how machine learning, explainable AI, and decision-oriented analytics can be combined to improve visibility into global shipment costs.

Using the SCMS Delivery History Dataset, the project developed an end-to-end analytical workflow to predict logistics costs, evaluate prediction performance, identify positive cost deviations, classify shipment risks, and prioritize shipments for further investigation.

The final XGBoost model achieved an **R² score of 0.7236**, with an MAE of **$3,618.26** and an RMSE of **$7,581.42** on the held-out test dataset.

Beyond prediction, the system introduced a structured decision-prioritization approach that identified 165 High- and Critical-priority shipments among 1,199 evaluated shipments. SHAP analysis provided additional insight into the factors influencing model predictions, while the Streamlit dashboard brought the analytical outputs together in an interactive interface.

### 🌟 Key Contributions

- Developed an end-to-end XGBoost regression pipeline for logistics cost prediction.
- Applied feature engineering and categorical preprocessing to shipment data.
- Evaluated model performance using MAE, RMSE, and R².
- Used SHAP to interpret model predictions and investigate important features.
- Developed residual-based positive cost deviation analysis.
- Implemented shipment cost-risk classification and robust decision prioritization.
- Built an interactive Streamlit dashboard for shipment-level investigation and operational insights.

### 🎯 Final Perspective

The central objective of this project is to move beyond predicting logistics costs and provide a structured way to identify shipments that deserve closer attention.

By connecting predictive modelling with explainability and decision prioritization, the system establishes a foundation for a more comprehensive logistics analytics application.

The next stage focuses on transforming the existing analytical implementation into a modular software application with backend APIs, persistent data storage, automated testing, and deployment capabilities.














