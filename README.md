# Logistics Cost Intelligence & Expenditure Review System

**Shipment-level financial reconciliation, explainable cost prediction and risk-based investigation prioritization for international logistics**

Data Engineering · Machine Learning · Financial Analytics · Explainable AI · Business Decision Intelligence

**Status:** Cloud-hosted decision-support research prototype

International logistics teams need reliable expenditure estimates, accurate financial records and a systematic way to decide which shipments deserve detailed investigation when analytical resources are limited.

This project transforms historical SCMS delivery records into a validated shipment-level analytical dataset, evaluates cost prediction across four generalization scenarios, explains the selected models using TreeSHAP, and translates expenditure deviations into transparent investigation priorities.

The working business application allows a manager to enter shipment planning information, generate and confirm a model-based estimate, record actual expenditure, investigate financial variance and export review recommendations without writing code.

[Launch Live Application](https://logistics-cost-intelligence.streamlit.app) · [Portfolio Case Study](https://abhishek-portfolio-sepia.vercel.app/projects/shipment-cost-prediction) · [Business Workflow](docs/business-workflow.md) · [Model Evaluation](docs/model-evaluation.md)

![Logistics Cost Intelligence — executive intelligence dashboard](docs/images/dashboard-overview.png)

## Results at a Glance

| Indicator | Verified result |
|---|---:|
| Original shipment line items | 10,324 |
| Unique shipment groups / eligible shipments | 7,030 / 5,991 |
| Shipment eligibility coverage | 85.22% |
| Reconciled historical freight and insurance expenditure | $69,780,443.39 |
| Previously omitted insurance recovered through accounting reconciliation | $460,354.85 |
| Model-validation comparisons | 24 |
| Random holdout MAE / R² | $3,973.64 / 0.7280 |
| MAE reduction versus median baseline, random holdout | 58.39% |
| MAE reduction versus median baseline, unseen purchase orders | 53.24% |
| Potential detailed-review workload reduction, random holdout | 86.91% |
| Positive deviations captured in the priority queue | 69.79% |
| Scenario-specific TreeSHAP explanations | 4,497 |
| Independently reproduced analytical reports | 12/12 |
| Automated tests passed in expanded application verification | 119/119 |
| Interactive application pages | 8 |

> **Interpretation:** All expenditure results are based on historical SCMS records. The insurance correction is an accounting reconciliation, not recovered cash. Positive prediction deviations are investigation indicators, not confirmed losses, overcharges or savings. Workload and cost-equivalent calculations are hypothetical operational scenarios.

## Contents

- [Business Problem and Solution](#1-business-problem-and-solution)
- [End-to-End Workflow and System Architecture](#2-end-to-end-workflow-and-system-architecture)
- [Dataset and Shipment-Level Data Engineering](#3-dataset-and-shipment-level-data-engineering)
- [Financial Reconciliation and Target Construction](#4-financial-reconciliation-and-target-construction)
- [Exploratory Data Analysis](#5-exploratory-data-analysis)
- [Leakage-Aware Feature Engineering](#6-leakage-aware-feature-engineering)
- [Machine Learning and Model Selection](#7-machine-learning-and-model-selection)
- [Validation Design and Predictive Performance](#8-validation-design-and-predictive-performance)
- [Expenditure Reconciliation and Deviation Analysis](#9-expenditure-reconciliation-and-deviation-analysis)
- [Risk Intelligence and Investigation Prioritization](#10-risk-intelligence-and-investigation-prioritization)
- [Global and Local Explainable AI](#11-global-and-local-explainable-ai)
- [Sensitivity and Robustness Analysis](#12-sensitivity-and-robustness-analysis)
- [Interactive Business Decision-Support Application](#13-interactive-business-decision-support-application)
- [Business Impact Simulation](#14-business-impact-simulation)
- [Scientific Verification and Engineering Quality](#15-scientific-verification-and-engineering-quality)
- [Repository Structure and Technology Stack](#16-repository-structure-and-technology-stack)
- [Installation and Reproduction](#17-installation-and-reproduction)
- [Limitations and Deployment Considerations](#18-limitations-and-deployment-considerations)
- [Documentation and Project Evidence](#19-documentation-and-project-evidence)

## 1. Business Problem and Solution

International shipment expenditure depends on multiple interacting factors, including shipment weight, shipment mode, product characteristics, contractual arrangements and logistical context.

Businesses need more than a prediction alone. They must reconcile the underlying financial data, understand why an estimate differs from observed expenditure and determine where to focus limited investigation effort.

This project addresses five questions:

1. **Financial integrity:** How should line-item records be aggregated to calculate total expenditure without double counting freight or omitting insurance?
2. **Prediction:** What logistics cost does a trained model estimate for a particular shipment?
3. **Generalization:** How reliably does the model perform on unseen purchase orders, projects and later historical periods?
4. **Investigation intelligence:** Which shipments exhibit high expenditure, high cost per kilogram or a large positive prediction deviation?
5. **Decision support:** How can management review, explain and prioritize these shipments through an accessible application?

### Analytical decision framework

| Layer | Question | Method |
|---|---|---|
| Descriptive analytics | What happened? | Shipment aggregation, financial reconciliation and expenditure analysis |
| Predictive analytics | What does the model estimate? | Regression and scenario-specific model selection |
| Diagnostic analytics | What contributes to that estimate or deviation? | Residual analysis and TreeSHAP |
| Decision intelligence | Which observed shipments should receive detailed review? | Validation-reference risk scoring and prioritization |
| Business analytics | What could focused review mean for analyst workload? | Scenario-based workload and labor-capacity calculations |

The system supports management decision-making; it does not independently certify invoices, establish an overpayment, or negotiate a freight quotation.

## 2. End-to-End Workflow and System Architecture

The architecture separates the offline research pipeline from on-demand shipment cost estimation and actual expenditure review.

```mermaid
flowchart TD
    A["Raw SCMS delivery records"] --> B["Data quality and shipment identity audit"]
    B --> C["Shipment-level aggregation"]
    C --> D["Financial reconciliation and eligibility checks"]
    D --> E["5,991 validated shipments"]
    E --> F["EDA and leakage-aware feature engineering"]
    F --> G["Random, PO-grouped, project-grouped and temporal splits"]
    G --> H["Six candidate regression configurations"]
    H --> I["Select models using validation MAE"]
    I --> J["Held-out predictions and error analysis"]
    I --> K["Verified packaged model artifacts"]
    J --> L["Validation-reference risk scoring"]
    J --> M["Global and local TreeSHAP"]
    J --> N["Feature and risk-weight sensitivity"]
    L --> O["Verified analytical reports"]
    M --> O
    N --> O
    O --> P["Historical analytics dashboard"]
    Q["New shipment planning information"] --> R["Target-independent inference"]
    K --> R
    R --> S["Confirm model-based estimate in session"]
    T["Actual freight and insurance"] --> U["Expenditure reconciliation"]
    S --> U
    U --> V["Variance and investigation priority"]
    O --> V
    V --> W["Review recommendations and exports"]
    O --> X["Business impact simulation"]
    P --> Y["Streamlit decision-support application"]
    W --> Y
    X --> Y
```

| Stage | Analytical output |
|---|---|
| Raw data inspection | Column types, missing values and reference integrity |
| Shipment reconstruction | One consolidated record per ASN/DN shipment |
| Financial verification | Reconciled freight, insurance and logistics expenditure |
| Exploratory analysis | Cost distribution and candidate explanatory variables |
| Feature preparation | Numerical and categorical regression inputs |
| Model development | Six regression configurations per scenario |
| Generalization evaluation | Independent held-out results for four split strategies |
| Explainability | Global importance and local prediction attribution |
| Risk evaluation | Reference-based investigation scores and priority categories |
| Sensitivity analysis | Weight ablation and risk-weight comparison |
| Business application | Estimate, confirm, reconcile, prioritize and export |
| Impact simulation | Hypothetical workload and labor-capacity scenarios |

The offline pipeline produces the reference reports and trained models. The expanded business workspace uses packaged models for target-independent inference, without requiring actual freight or insurance at the estimation stage.

## 3. Dataset and Shipment-Level Data Engineering

The project uses the historical **SCMS Delivery History Dataset**, which contains supply-chain delivery and product-line information.

The source data includes shipment and purchase-order identifiers, project context, country, fulfillment arrangements, shipment mode, product information, delivery dates, freight, weight and line-item insurance.

[Historical source dataset](data/SCMS_Delivery_History_Dataset.csv)

### Source population

| Dataset characteristic | Verified value |
|---|---:|
| Raw line items | 10,324 |
| Raw columns | 33 |
| Unique ASN/DN shipment groups | 7,030 |
| Single-line shipment groups | 5,580 |
| Multi-line shipment groups | 1,450 |
| Maximum line items associated with one shipment | 54 |
| Validated shipments | 5,991 |
| Excluded shipment groups | 1,039 |
| Eligible multi-line shipments | 1,196 |

### Why shipment-level aggregation matters

An order can contain several products that are delivered as part of one physical shipment. The dataset is initially organized at line-item granularity: a row is not necessarily an independent shipment.

Shipment freight and shipment weight are recorded at shipment level, while insurance is recorded at line-item level.

Treating every line item as a shipment can duplicate shared freight and weight. Conversely, retaining only one line item can omit insurance associated with other items in the shipment.

### Shipment identity and reference integrity

Each shipment is reconstructed using its ASN/DN identifier.

The original structure audit found:

- One designated first line per shipment group.
- No shipment groups without a first line.
- No groups with multiple first lines.
- 2,445 freight references and 2,445 weight references pointing to first lines within the same shipment.
- No cross-shipment references in those audited records.

Textual freight and weight references are not equivalent to independent numerical measurements, and must not be indiscriminately converted to zero or added together.

```mermaid
flowchart TD
    A["10,324 product line-item records"] --> B["Group by ASN/DN identifier"]
    B --> C["7,030 shipment groups"]
    C --> D["Validate first line and reference consistency"]
    D --> E["Retain shipment-level freight and weight once"]
    D --> F["Aggregate complete line-item insurance"]
    E --> G["Construct shipment-level financial record"]
    F --> G
    G --> H{"Eligibility validation"}
    H -->|"Eligible"| I["5,991 validated shipments"]
    H -->|"Excluded"| J["1,039 groups with audit reasons"]
    I --> K["Regression and expenditure analysis"]
```

### Eligibility validation

The maintained data pipeline checks valid shipment identity, reference integrity, complete insurance, positive weight and consistency of required shipment-level attributes.

Valid numerical freight and weight are required by the analytical eligibility rules. Missing insurance is not silently replaced with zero to construct a supposedly verified target.

Of the 7,030 raw shipment groups, 5,991 met the project's eligibility criteria:

$$
\mathrm{Coverage}=\frac{5991}{7030}\times100\approx85.22\%.
$$

The remaining 1,039 groups are retained in the local audit output with exclusion information. The exclusion criteria improve target integrity, but can introduce selection bias.

Implementation: [data pipeline](src/data_pipeline.py) · [data and financial audit](docs/data-and-financial-audit.md).

## 4. Financial Reconciliation and Target Construction

The prediction target must be financially consistent before any regression model is fitted.

### Aggregation at correct economic granularity

Let shipment $i$ contain line items indexed by $j\in L_i$.

Define:

| Symbol | Meaning |
|---|---|
| $F_i$ | Total shipment freight in USD, counted once |
| $W_i$ | Shipment weight in kilograms, counted once |
| $I_{ij}$ | Insurance associated with line item $j$ |
| $y_i$ | Actual total logistics cost in USD |

The reconciled insurance for shipment $i$ is

$$
I_i=\sum_{j\in L_i}I_{ij}.
$$

The regression target is

$$
\boxed{y_i=F_i+\sum_{j\in L_i}I_{ij}}.
$$

The weight is used at shipment level; it is not summed simply because several line items share a shipment reference.

### Verified historical expenditure

| Financial component | Reconciled amount |
|---|---:|
| Shipment freight | $67,540,938.75 |
| Aggregated line-item insurance | $2,239,504.64 |
| **Total logistics expenditure** | **$69,780,443.39** |

These amounts refer to the validated historical population of 5,991 shipments.

### Historical accounting correction

The earlier first-line-based target understated insurance for multi-line shipments. Comparing the earlier and maintained targets across the same eligible population gives:

| Measure | Verified result |
|---|---:|
| Earlier comparable target total | $69,320,088.54 |
| Corrected comparable target total | $69,780,443.39 |
| Shipments with an increased target | 1,192 |
| Shipments with a decreased target | 0 |
| **Cumulative accounting correction** | **$460,354.85** |

The correction is

$$
69780443.39-69320088.54=460354.85.
$$

This is previously omitted historical insurance expenditure. It is not new revenue, a commercial saving, a recovered overpayment or evidence that the business avoided that expense.

The updated target is used by the maintained analytical pipeline instead of relying on outdated notebook-level cost aggregates.

See [Financial Audit](docs/data-and-financial-audit.md) and [Historical Comparison](docs/historical-comparison.md).

## 5. Exploratory Data Analysis

EDA examined the dataset at both original line-item and reconstructed shipment levels.

### Data quality investigation

The initial source audit investigated missing values, mixed numerical and textual representations, first-line references, categorical consistency and insurance completeness.

Examples of reported raw-data issues include:

- 360 missing line-item shipment-mode entries.
- 287 missing line-item insurance entries.
- Freight and weight fields containing non-numeric references or unavailable values.
- Multiple line items sharing the same shipment-level attributes.

These figures refer to the original raw records. Eligibility is determined after constructing the shipment-level record, not by simply subtracting line-item missing-value counts from the number of shipments.

### Validated shipment cost distribution

| Statistic | Historical logistics cost |
|---|---:|
| Minimum | $0.77 |
| First quartile | $2,270.22 |
| Median | $6,255.27 |
| Mean | $11,647.55 |
| Third quartile | $15,307.62 |
| Standard deviation | $16,279.91 |
| Maximum | $290,501.78 |

The mean exceeds the median and the upper range is substantially wider, motivating evaluation of a log-transformed regression target alongside direct USD regression.

### Operational dimensions explored

The available records support investigation of:

- Shipment weight and size.
- Shipment mode and fulfillment characteristics.
- Country and organizational context.
- Product price and quantity characteristics.
- Cost-per-kilogram and expenditure variation.
- Relationships among shipment-level attributes and cost.

Cost per kilogram and realized expenditure are diagnostic variables, not valid target-independent predictors of the same actual cost. The project explicitly separates predictive and post-expenditure analyses.

## 6. Leakage-Aware Feature Engineering

The maintained regression pipeline uses **20 original predictive features**, comprising 11 numerical and nine categorical features.

The exact maintained definitions and transformations are implemented in [src/features.py](src/features.py).

| Feature category | Role |
|---|---|
| Numerical inputs | Quantitative shipment, quantity, weight and commercial characteristics |
| Categorical inputs | Relevant shipment and product context |
| Shipment identifiers | Data joining, evaluation grouping and traceability only |
| Actual cost and realized cost efficiency | Excluded from the cost-estimation feature set |
| Realized delivery outcomes | Excluded from the cost-estimation feature set |

### Target leakage controls

The following must not be used to predict total actual logistics cost:

- Actual freight expenditure.
- Actual aggregated insurance expenditure.
- Total actual logistics cost.
- Cost-per-kilogram calculated using actual expenditure.
- Realized delivery outcomes.
- Direct shipment identifiers acting as memorization shortcuts.

Purchase-order and project information is also used in the evaluation split design to test group-level generalization.

Preprocessing is fitted inside the training pipeline. Numerical and categorical transformation parameters are learned from appropriate training data rather than the entire historical dataset.

```mermaid
flowchart TD
    A["Validated shipment record"] --> B["Separate target from predictors"]
    B --> C["11 numerical inputs"]
    B --> D["9 categorical inputs"]
    B --> X["Actual freight, insurance and realized outcomes excluded"]
    C --> E["Training-fitted numerical preprocessing"]
    D --> F["Training-fitted categorical encoding"]
    E --> G["Model-ready representation"]
    F --> G
    G --> H["Regression model"]
    H --> I["Target-independent cost estimate"]
```

A leakage-aware design is not a guarantee that all predictors are genuinely available at the intended commercial decision time. In particular, pre-dispatch availability of verified shipment weight has not been established in this historical dataset.

## 7. Machine Learning and Model Selection

### Regression problem

For shipment features $\mathbf{x}_i$, the predictive task is to estimate the reconciled cost target $y_i$:

$$
\hat y_i=f(\mathbf{x}_i).
$$

Unlike a classification task, the output is a continuous modeled expenditure in USD.

### Six candidate configurations

| Configuration | Motivation | Main trade-off |
|---|---|---|
| Median baseline | Simple, reproducible reference estimate | Ignores individual shipment characteristics |
| Ridge regression | Regularized linear regression benchmark | Limited ability to represent nonlinear interactions |
| Random Forest | Tree ensemble capturing nonlinear relationships | May extrapolate poorly beyond historical patterns |
| XGBoost Direct | Boosted-tree prediction of original USD cost | Large absolute errors can strongly influence the objective |
| XGBoost Log | Boosted-tree modeling of a transformed cost target | Retransformation may produce aggregate underestimation |
| XGBoost Calibrated Log | Investigates retransformation adjustment | A correction for aggregate bias need not improve MAE |

The comparison evaluates six configurations across four generalization scenarios, producing 24 model-validation comparisons.

### Direct and log-transformed targets

The direct configuration models the target in USD:

$$
y_i^{\mathrm{direct}}=y_i.
$$

The log configuration models

$$
z_i=\log(1+y_i).
$$

Predictions in transformed space are converted back to cost units using

$$
\hat y_i=\exp(\hat z_i)-1.
$$

Log transformation compresses the right tail of the cost distribution and can improve the balance between errors for smaller and larger historical shipments.

The calibrated log configuration investigates a smearing-factor-style retransformation adjustment. Such adjustment can address systematic retransformation bias, but does not necessarily minimize held-out MAE. The four selected models reported in the final benchmark do not use a non-unit smearing factor.

### Why XGBoost

XGBoost is a regularized gradient-boosted tree ensemble. A standard representation is

$$
\hat z_i=\sum_{m=1}^{M}f_m(\mathbf{x}_i),
$$

where each $f_m$ represents a learned tree contribution.

Its general training objective combines a prediction loss with a tree-complexity penalty:

$$
\mathcal L=\sum_i \ell(y_i,\hat y_i)+\sum_m\Omega(f_m).
$$

The exact target space depends on the evaluated configuration.

XGBoost was selected for all four reported scenarios because the relevant direct or log form achieved the lowest observed validation MAE among tested configurations. The selection was not based solely on random holdout performance or on a claim that boosting is universally superior.

### Validation MAE comparison

All values in the following table are validation-set MAE in USD, not final test MAE.

| Configuration | Random | PO grouped | Project grouped | Temporal |
|---|---:|---:|---:|---:|
| Median baseline | 9,218.11 | 9,596.30 | 9,386.56 | 11,649.60 |
| Ridge | 7,188.42 | 7,469.28 | 8,617.03 | 9,465.38 |
| Random Forest | 4,563.94 | 4,373.38 | 6,723.66 | 6,704.46 |
| XGBoost Direct | 4,354.63 | **4,056.23** | 6,045.92 | 6,997.65 |
| XGBoost Log | **4,190.34** | 4,081.67 | **5,986.78** | **6,596.23** |
| XGBoost Calibrated Log | 4,497.74 | 4,363.25 | 6,482.10 | 7,211.85 |

Model selection uses validation MAE; the test partitions are reserved for reporting the selected model's generalization performance.

Implementation: [model configurations](src/models.py) · [benchmark pipeline](src/benchmark.py) · [validation results](reports/validation_results.csv).

## 8. Validation Design and Predictive Performance

A single random split can overestimate how effectively a model transfers to genuinely new business circumstances.

### Four evaluation strategies

```mermaid
flowchart TD
    A["5,991 validated shipments"] --> B["Random split"]
    A --> C["Purchase-order-grouped split"]
    A --> D["Project-grouped split"]
    A --> E["Temporal split"]
    B --> F["General historical holdout"]
    C --> G["Unseen purchase-order groups"]
    D --> H["Unseen project groups"]
    E --> I["Later scheduled-delivery period"]
    F --> J["Train / validation / test"]
    G --> J
    H --> J
    I --> J
    J --> K["Select model with validation MAE"]
    K --> L["Evaluate held-out performance"]
```

| Evaluation scenario | Training | Validation | Test | Purpose |
|---|---:|---:|---:|---|
| Random | 3,594 | 1,198 | 1,199 | General historical prediction error |
| Purchase order grouped | 3,594 | 1,189 | 1,208 | Transfer across unseen purchase orders |
| Project grouped | 3,865 | 1,239 | 887 | Transfer across unseen project groups |
| Temporal | 3,594 | 1,194 | 1,203 | Generalization to a later scheduled-delivery period |

The temporal split is constructed using scheduled delivery dates, not independently verified cost-estimation event timestamps.

The four test populations are scenario-specific and may overlap. They must not be treated as four mutually disjoint historical datasets.

### Regression evaluation metrics

Mean absolute error measures average absolute prediction error:

$$
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|.
$$

Root mean squared error penalizes larger errors:

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}.
$$

Coefficient of determination measures explained variation relative to a constant mean predictor:

$$
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}
{\sum_i(y_i-\bar y)^2}.
$$

Weighted absolute percentage error and aggregate error are also examined:

$$
\mathrm{WAPE}=100\frac{\sum_i|y_i-\hat y_i|}{\sum_i y_i},
$$

$$
\mathrm{AggregateError}=100\frac{\sum_i\hat y_i-\sum_i y_i}{\sum_i y_i}.
$$

Signed prediction bias is the mean of predicted cost minus actual cost. Negative bias means modeled underestimation on average.

### Verified held-out predictive performance

| Scenario | Selected model | Test shipments | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| Random | XGBoost Log | 1,199 | $3,973.64 | $9,089.19 | 0.7280 |
| Purchase order grouped | XGBoost Direct | 1,208 | $3,794.91 | $6,852.10 | 0.7184 |
| Project grouped | XGBoost Log | 887 | $4,480.12 | $10,577.31 | 0.4006 |
| Temporal | XGBoost Log | 1,203 | $7,593.95 | $14,861.43 | 0.3813 |

### Improvement relative to the scenario-specific median baseline

| Scenario | Test median baseline MAE | Selected model test MAE | MAE reduction |
|---|---:|---:|---:|
| Random | $9,550.44 | $3,973.64 | 58.39% |
| Purchase order grouped | $8,115.61 | $3,794.91 | 53.24% |
| Project grouped | $7,524.03 | $4,480.12 | 40.46% |
| Temporal | $11,430.35 | $7,593.95 | 33.56% |

$$
\mathrm{MAEReduction}=100\left(1-
\frac{\mathrm{MAE}_{\mathrm{model}}}{\mathrm{MAE}_{\mathrm{baseline}}}
\right).
$$

### Aggregate financial prediction behavior

| Scenario | WAPE | Mean prediction bias | Aggregate error |
|---|---:|---:|---:|
| Random | 32.64% | −$1,611.10 | −13.24% |
| Purchase order grouped | 35.20% | +$749.45 | +6.95% |
| Project grouped | 47.21% | −$2,138.03 | −22.53% |
| Temporal | 53.42% | −$2,098.15 | −14.76% |

The model can improve MAE relative to a simple baseline while still systematically underestimating or overestimating the aggregate expenditure of a holdout population.

### Interpretation

The random and purchase-order-grouped evaluations achieve stronger predictive results than the project-grouped and temporal evaluations. The temporal R² of 0.3813 and WAPE of 53.42% are especially important for interpreting the practical limitations of the historical model.

The report therefore presents all four scenarios rather than treating random holdout R² as a proxy for guaranteed future performance.

Evidence: [split implementation](src/splits.py), [split manifest](reports/split_manifest.csv), [test predictions](reports/test_predictions.csv), [test results](reports/test_results.csv), [model evaluation report](docs/model-evaluation.md).

## 9. Expenditure Reconciliation and Deviation Analysis

The regression estimate provides a statistical reference. It is not by itself an approved freight budget or a confirmed fair-market price.

Once actual freight and insurance are available, expenditure can be reconciled against the model estimate.

For shipment $i$:

$$
r_i=y_i-\hat y_i.
$$

The signed residual $r_i$ is positive when actual expenditure exceeds the model estimate and negative when actual expenditure is below it.

Define

$$
d_i^+=\max(0,r_i),
\qquad
d_i^-=\max(0,-r_i).
$$

The positive and negative deviation magnitudes are kept separate:

$$
\sum_i r_i=\sum_i d_i^+-\sum_i d_i^-.
$$

The realized cost per kilogram is

$$
c_i=\frac{y_i}{W_i},
\qquad W_i>0.
$$

This is a cost-efficiency indicator for historical review, not a physical measure of service quality.

### Random holdout expenditure reconciliation

| Measure | Amount |
|---|---:|
| Actual total expenditure | $14,595,144.39 |
| Model-estimated total expenditure | $12,663,440.22 |
| Actual minus estimated total | $1,931,704.17 |
| Aggregate positive deviations | $3,348,047.60 |
| Aggregate negative deviation magnitude | $1,416,343.44 |

Small rounding differences can arise when independently rounded displayed components are combined.

A positive deviation may result from model underestimation, legitimate operational requirements, unusual shipment characteristics, accounting issues or a cost worthy of investigation. The project does not label every positive deviation as an incorrect charge.

This distinction is fundamental to the financial interpretation of the business application.

## 10. Risk Intelligence and Investigation Prioritization

A high absolute cost is not always unusual for its shipment type. Similarly, a low total-cost shipment can have a disproportionately high cost per kilogram.

The retrospective risk engine combines three indicators to prioritize review:

1. Actual logistics cost.
2. Actual cost per kilogram.
3. Positive prediction deviation.

### Empirical reference percentiles

Each indicator is transformed relative to the scenario's historical validation reference population.

For a value $x$ and reference observations $u_1,\ldots,u_m$, the implemented midrank empirical percentile can be written as

$$
P(x)=\frac{\#\{u_j<x\}+\#\{u_j\le x\}}{2m}.
$$

This handles ties while mapping the indicator to a common scale between zero and one.

The positive-deviation indicator is assigned zero percentile contribution when the shipment has no positive deviation. Validation-reference distributions, rather than test-population ranks, are used when scoring held-out shipments.

### Weighted investigation score

Let $P_y$, $P_c$ and $P_d$ denote the cost, cost-per-kg and positive-deviation percentile components.

The maintained default score is

$$
S_i=0.30P_y(y_i)+0.30P_c(c_i)+0.40P_d(d_i^+).
$$

The application can express this score on a 0–100 scale as $100S_i$.

| Score component | Weight |
|---|---:|
| Actual logistics expenditure | 30% |
| Actual cost per kilogram | 30% |
| Positive prediction deviation | 40% |

### Risk classification

| Priority | Normalized score | Suggested review interpretation |
|---|---|---|
| Critical | At least 0.90 | Highest-priority detailed investigation |
| High | 0.75 to below 0.90 | Prioritized detailed investigation |
| Medium | 0.50 to below 0.75 | Routine screening and contextual review |
| Low | Below 0.50 | Standard financial controls and monitoring |

These are **investigation-priority categories**, not estimated probabilities of a financial loss or confirmed overcharging.

```mermaid
flowchart TD
    A["Actual shipment cost"] --> B["Cost percentile"]
    C["Actual cost / shipment weight"] --> D["Cost-per-kg percentile"]
    E["Positive actual-minus-estimated deviation"] --> F["Deviation percentile"]
    R["Scenario validation reference"] --> B
    R --> D
    R --> F
    B --> G["Weighted investigation score"]
    D --> G
    F --> G
    G --> H["Low, Medium, High, Critical"]
    H --> I["Rank and filter review candidates"]
    I --> J["Shipment investigation and management review"]
```

### Priority population across evaluation scenarios

| Scenario | Test shipments | Critical | High | Medium | Low | High + Critical |
|---|---:|---:|---:|---:|---:|---:|
| Random | 1,199 | 23 | 134 | 391 | 651 | 157 |
| Purchase order grouped | 1,208 | 9 | 128 | 312 | 759 | 137 |
| Project grouped | 887 | 3 | 109 | 298 | 477 | 112 |
| Temporal | 1,203 | 10 | 102 | 390 | 701 | 112 |

The scoring reference is scenario-specific. A numerical priority score is interpreted in the context of the model and historical reference distribution used to calculate it.

### Verified random holdout prioritization

| Investigation indicator | Result |
|---|---:|
| Total evaluated shipments | 1,199 |
| High and critical priority shipments | 157 |
| Proportion prioritized | 13.09% |
| Total observed positive deviations | $3,348,047.60 |
| Positive deviations within priority shipments | $2,336,765.70 |
| Share of positive deviations concentrated in priority queue | 69.79% |
| Concentration ratio | 5.33× |

For a selected set of priority shipments $H$,

$$
\mathrm{Capture}=\frac{\sum_{i\in H}d_i^+}{\sum_i d_i^+}.
$$

$$
\mathrm{ConcentrationRatio}=\frac{\mathrm{Capture}}{|H|/n}.
$$

The priority set holds 69.79% of the observed positive deviations while representing 13.09% of shipments.

This is a retrospective concentration effect. Approximately 30.21% of positive deviations remain outside the priority population, so the framework is not a justification for discontinuing routine financial controls.

Evidence: [risk engine](src/risk.py), [risk references](reports/risk_reference.csv), [risk summary](reports/risk_summary.csv), [shipment-level scores](reports/shipment_risk_scores.csv).

## 11. Global and Local Explainable AI

The project uses native XGBoost TreeSHAP contributions to explain the selected model's prediction.

### Global feature importance

Global importance summarizes the average magnitude of feature contributions over the corresponding held-out population:

$$
\mathrm{Importance}_j=\frac{1}{n}\sum_{i=1}^{n}|\phi_{ij}|.
$$

One-hot encoded contributions are aggregated to their original feature groups so that decision-makers can consider the original shipment variables rather than individual encoded category columns.

Shipment weight is the leading feature in all four selected models.

The leading role of weight explains the model's dependence on this input; it does not establish that changing a physical shipment's weight by a specified amount will causally reduce its cost by the same amount as the model attribution.

[Global importance evidence](reports/shap_global_importance.csv)

### Local prediction explanation

For a particular model and shipment, the TreeSHAP decomposition can be represented as

$$
g_i=\phi_0+\sum_{j=1}^{p}\phi_{ij},
$$

where $g_i$ is the output in the model's prediction space.

- Direct-target models are explained in USD space.
- Log-target models are explained in log1p(USD) space.

For the selected log-target models, the corresponding cost prediction is reconstructed through

$$
\hat y_i=\exp\left(\phi_0+\sum_j\phi_{ij}\right)-1.
$$

The individual log-space contributions must not be relabeled as additive dollar contributions. Reconstruction occurs after summing the contributions in model output space.

The dashboard provides local shipment explanations to help users understand factors contributing to the estimate.

### Explanation verification

| Scenario | Explanations | Output space | Maximum cost reconstruction error |
|---|---:|---|---:|
| Random | 1,199 | log1p(USD) | $0.49 |
| Purchase order grouped | 1,208 | USD | $0.07 |
| Project grouped | 887 | log1p(USD) | $0.55 |
| Temporal | 1,203 | log1p(USD) | $0.83 |
| **Total** | **4,497** | Scenario-specific | — |

These are rounded maxima from the numerical SHAP verification report. The raw output-space additivity checks and transformation-aware cost reconstruction checks are both recorded.

The 4,497 explanations cover scenario-specific test records, not 4,497 necessarily distinct shipments.

[SHAP implementation](src/explainability.py) · [Local explanations](reports/shap_local_explanations.csv) · [SHAP numerical verification](reports/shap_verification.csv)

## 12. Sensitivity and Robustness Analysis

### Feature dependence: shipment weight

Shipment weight is the leading global feature in the selected models. An ablation experiment investigates how much the model's validation performance depends on its availability.

For the reported random validation scenario:

| Model | Full-feature MAE | MAE without weight |
|---|---:|---:|
| XGBoost Direct | $4,354.63 | $4,461.05 |
| XGBoost Log | $4,190.34 | $4,374.15 |

Across the four validation scenarios and two XGBoost target configurations, removing shipment weight increases observed validation MAE by approximately 1.35% to 12.02%.

The sensitivity result reinforces the need to establish whether reliable shipment weight is available at the intended prediction time.

[Feature sensitivity report](reports/feature_sensitivity.csv)

### Risk-weight sensitivity

The score uses configurable non-negative weights summing to one.

$$
S_i(w)=w_yP_y(y_i)+w_cP_c(c_i)+w_dP_d(d_i^+),
$$

$$
w_y+w_c+w_d=1.
$$

Alternative weights change the emphasis on absolute expenditure, cost per kilogram or positive deviation, potentially changing which shipments enter the detailed review queue.

Priority stability is evaluated using the overlap between the default high-priority set $A$ and the alternative high-priority set $B$.

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}.
$$

A higher Jaccard similarity indicates greater overlap between the two selected sets. It does not establish that either scoring policy is economically optimal.

[Risk sensitivity report](reports/risk_sensitivity.csv) · [Sensitivity implementation](src/sensitivity.py).

## 13. Interactive Business Decision-Support Application

The expanded Streamlit application contains eight pages.

| Page | Purpose |
|---|---|
| Executive Overview | Historical expenditure, shipment coverage and selected-model results |
| Model Evaluation | Validation scenarios, model performance and generalization |
| Risk Intelligence | Expenditure, risk categories and review concentration |
| Shipment Investigation | Record-level review and filtering |
| SHAP Explainability | Global and local model explanations |
| Sensitivity and Methodology | Feature dependence, scoring assumptions and technical verification |
| Shipment Cost Workspace | Target-independent estimation and actual expenditure review |
| Business Impact Simulator | Hypothetical review workload and labor-capacity impact |

The six historical analytics views consume the verified analytical reports. The two business views extend the original dashboard with on-demand management workflows.

![Expenditure and investigation intelligence](docs/images/business-results.png)

### Manager-operated expenditure workflow

The workspace supports historical shipment demonstrations and custom shipment planning inputs.

```mermaid
flowchart TD
    A["Enter shipment planning information"] --> B["Validate input fields"]
    B --> C["Load trained temporal model"]
    C --> D["Generate exploratory cost estimate"]
    D --> E["Confirm estimate within application session"]
    E --> F["Enter actual freight and insurance"]
    F --> G["Calculate reconciled expenditure"]
    G --> H["Compare actual against confirmed estimate"]
    H --> I["Reference-based investigation scoring"]
    I --> J["Review recommendations and export record"]
```

The estimate is generated using the packaged temporal XGBoost Log model. Actual freight or insurance is not required to generate the estimate.

After the user confirms the estimate, actual freight and insurance can be entered separately. The application calculates actual cost, financial variance, cost per kilogram, investigation score and suggested review priority.

This design preserves the distinction between prediction using planning inputs and investigation using realized expenditure.

### Verified historical business demonstration

| Field | Historical shipment example |
|---|---|
| Shipment identifier | DN-3489 |
| Destination | Nigeria |
| Shipment mode | Air Charter |
| Weight | 935 kg |
| Model-estimated expenditure | $14,588.13 |
| Actual expenditure | $49,230.61 |
| Positive variance | $34,642.48 |
| Investigation score | 96.38 / 100 |
| Review category | Critical |

Local verification reproduced the example using the business workspace. A large positive variance does not establish that the shipment was incorrectly billed; it indicates an investigation priority within the historical model and reference context.

### Interactive capabilities

- Historical and custom shipment modes.
- Target-independent model inference.
- Estimate confirmation within the current application session.
- Financial reconciliation of actual freight and insurance.
- Scenario-reference investigation scores and priority categories.
- Review recommendations and downloadable records.
- Business-impact scenario analysis.

The application provides exploratory on-demand estimates from historical trained models. It is not a validated contemporary freight quotation service.

[Launch Streamlit application](https://logistics-cost-intelligence.streamlit.app) · [Manager workflow documentation](docs/business-workflow.md)

## 14. Business Impact Simulation

The business impact simulator investigates the hypothetical change in detailed-review workload if the random holdout priority population were used to focus analyst attention.

### Audited workload basis

| Review strategy | Historical shipments |
|---|---:|
| Conventional detailed review of all shipments | 1,199 |
| Priority-based detailed review | 157 |
| Fewer detailed reviews | 1,042 |

The potential reduction in detailed review volume is

$$
\frac{1199-157}{1199}\times100=86.91\%.
$$

The priority queue contains 69.79% of the observed positive deviation magnitude. Approximately 30.21% remains outside the priority queue.

### Illustrative labor-capacity scenario

Assume 30 minutes per detailed review and an analyst labor cost of $25/hour.

| Indicator | Illustrative value |
|---|---:|
| Review time per shipment | 30 minutes |
| Conventional detailed review hours | 599.5 |
| Priority-based detailed review hours | 78.5 |
| Potential analyst hours released | 521.0 |
| Equivalent labor capacity at $25/hour | $13,025.00 |

Let $n$ be the full review population, $k$ the priority population, $t$ the assumed hours per detailed review and $a$ the assumed analyst hourly cost.

$$
\Delta H=(n-k)t,
\qquad
\mathrm{LaborCapacityEquivalent}=\Delta H\times a.
$$

The returned values are illustrative operational calculations. They assume identical review times in the compared workflows and do not include implementation costs or the cost of routine controls for the remaining shipments. Released staff capacity is not necessarily cash savings.

The appropriate use is prioritization of **additional detailed review**, while maintaining routine controls and business-specific review policies.

Implementation: [business impact calculation](src/business_impact.py) and [application simulator](dashboard/business_impact.py).

## 15. Scientific Verification and Engineering Quality

### Independent analytical reproduction

The analytical pipeline was regenerated from the raw dataset in an isolated Git worktree using a clean Python environment.

| Verification result | Evidence |
|---|---:|
| Reproduced analytical reports | 12/12 |
| Original analytical test suite | 67/67 passed |
| Relative numerical tolerance | 1e−5 |
| Absolute numerical tolerance | 1e−4 |
| Runtime columns | Excluded from numerical comparison |
| Original audited integration commit | `d53ae4a` |

The original analytical test suite covers data engineering, financial reconciliation, model integrity, risk scoring, SHAP reconstruction and dashboard functionality.

### Expanded application verification

| Engineering indicator | Verified result |
|---|---|
| Complete expanded application test suite | 119/119 passed |
| Packaged model artifacts | Four scenario-specific models |
| Artifact integrity | SHA-256 checks passed |
| Verified historical estimation demonstration | DN-3489 |
| Cloud application import fix | `982bfba` |
| Application entry point | `dashboard/app.py` |

The expanded suite adds automated coverage for inference, expenditure review, workspace operation and business impact calculations.

The recorded local environment used Python 3.12 on macOS ARM64; the application is also deployed on Streamlit Cloud. Cloud application availability does not establish full cross-platform analytical reproduction.

### Verification design

- Reconcile raw shipment references and financial targets.
- Confirm train, validation and test population integrity.
- Reproduce validation-based model selection and held-out metrics.
- Validate prediction and risk report consistency.
- Verify global and local SHAP reconstruction.
- Inspect model-artifact fingerprints.
- Test target-independent inference and input validation.
- Test financial calculations, workspace states and export behavior.
- Validate hypothetical workload calculations.

See [Reproducibility Guide](docs/reproducibility.md), [Reproducibility Manifest](docs/reproducibility-manifest.json), [Model Artifact Manifest](docs/model-artifact-manifest.json) and [Automated Tests](tests/).

## 16. Repository Structure and Technology Stack

```text
shipment-cost-prediction-xgboost/
├── data/
│   └── SCMS_Delivery_History_Dataset.csv
├── src/
│   ├── data_pipeline.py
│   ├── features.py
│   ├── splits.py
│   ├── models.py
│   ├── benchmark.py
│   ├── metrics.py
│   ├── risk.py
│   ├── explainability.py
│   ├── sensitivity.py
│   ├── inference.py
│   ├── business_review.py
│   └── business_impact.py
├── artifacts/
│   └── models/
│       ├── random.joblib
│       ├── purchase_order_grouped.joblib
│       ├── project_grouped.joblib
│       └── temporal.joblib
├── reports/
│   ├── validation_results.csv
│   ├── test_results.csv
│   ├── test_predictions.csv
│   ├── split_manifest.csv
│   ├── risk_reference.csv
│   ├── risk_summary.csv
│   ├── shipment_risk_scores.csv
│   ├── risk_sensitivity.csv
│   ├── feature_sensitivity.csv
│   ├── shap_global_importance.csv
│   ├── shap_local_explanations.csv
│   └── shap_verification.csv
├── dashboard/
│   ├── app.py
│   ├── business_workspace.py
│   └── business_impact.py
├── notebooks/
│   └── 01_data_understanding.ipynb
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_model_integrity.py
│   ├── test_risk.py
│   ├── test_explainability.py
│   ├── test_inference.py
│   ├── test_business_review.py
│   ├── test_business_workspace.py
│   ├── test_business_impact.py
│   └── test_dashboard.py
├── docs/
│   ├── system-architecture.md
│   ├── data-and-financial-audit.md
│   ├── model-evaluation.md
│   ├── risk-and-explainability.md
│   ├── business-workflow.md
│   ├── historical-comparison.md
│   ├── reproducibility.md
│   ├── reproducibility-manifest.json
│   ├── model-artifact-manifest.json
│   └── images/
│       ├── dashboard-overview.png
│       └── business-results.png
├── environment.yml
├── requirements.txt
├── requirements-lock.txt
├── CHANGELOG.md
├── LICENSE
└── README.md
```

Generated processed data and temporary Python caches are local artifacts. The source dataset, selected model bundles, analytical reports and maintained code support reproduction and the public application.

The historical notebook and legacy artifacts document earlier experimentation, but their superseded outputs do not replace the maintained shipment-level verification.

### Technology stack

| Layer | Technologies |
|---|---|
| Programming and data engineering | Python, Pandas, NumPy |
| Regression and preprocessing | scikit-learn, Ridge, Random Forest |
| Gradient boosting | XGBoost |
| Explainable AI | Native TreeSHAP contributions |
| Model serialization | Joblib |
| Visualization | Plotly |
| User interface | Streamlit |
| Engineering | Git, Pytest, SHA-256 artifact verification |
| Environment management | Conda, pinned Python dependencies |
| Deployment | Streamlit Cloud |

## 17. Installation and Reproduction

Python 3.12 is recommended. The verified local environment uses macOS ARM64 with Python 3.12.14 and 3.12.16.

### Clone and configure the environment

```bash
git clone https://github.com/abhisarthak/shipment-cost-prediction-xgboost.git

cd shipment-cost-prediction-xgboost

conda env create -f environment.yml
conda activate shipment-intelligence

python -m pip check
```

The Conda configuration includes the OpenMP dependency needed by XGBoost in the verified macOS environment. The requirements and lock files describe the project's dependency configuration.

### Launch the dashboard

```bash
python -m streamlit run dashboard/app.py
```

The committed analytical reports and selected packaged models enable the application to run without first regenerating every research artifact.

Select **Shipment Cost Workspace** to generate and review an estimate, or **Business Impact Simulator** to explore hypothetical workload scenarios.

Alternatively, open the [public Streamlit application](https://logistics-cost-intelligence.streamlit.app).

### Reproduce the analytical pipeline from the source data

Follow the [reproducibility instructions](docs/reproducibility.md) and use the verified environment when comparing analytical outputs.

```bash
python -m src.data_pipeline
python -m src.benchmark
python -m src.sensitivity
python -m src.risk
python -m src.explainability
```

These commands regenerate analytical artifacts. Use an isolated checkout or worktree if you want to compare reproduced artifacts against the committed reference files without modifying them.

### Run automated verification

```bash
python -m pytest tests/ -v
```

The original 67-test analytical verification and the expanded 119-test application verification refer to their documented project versions and environments. Test outcomes may vary if dependencies or input artifacts change.

## 18. Limitations and Deployment Considerations

The project is a cloud-hosted research and decision-support prototype, not a production freight quotation or financial audit service.

### Data and model limitations

- The historical SCMS records are not a current-market freight pricing dataset.
- Eligibility filtering can introduce selection bias.
- The prediction-time availability of verified shipment weight has not been established.
- The temporal evaluation uses scheduled delivery dates rather than independently verified estimation timestamps.
- Model generalization degrades on project-grouped and temporal evaluations.
- Selected models exhibit scenario-dependent aggregate prediction bias.
- Test populations across validation scenarios may overlap.

### Investigation limitations

- The risk score is a heuristic reference-based investigation priority, not a calibrated probability of financial loss.
- Positive deviations can reflect prediction error or legitimate operating circumstances.
- SHAP explanations describe modeled associations, not causal effects.
- The priority queue does not capture all positive prediction deviations.
- Routine financial review and independent invoice validation remain necessary.

### Business application limitations

- Confirmed estimates persist within the current session; durable enterprise workflow persistence is not established.
- Custom estimates are exploratory and do not constitute validated current-market quotations.
- Invoice extraction and ERP integration are not implemented.
- Hypothetical analyst labor capacity is not measured customer savings.
- Production security, commercial scalability and full cross-platform analytical reproduction have not been established.

A production system would require verified planning-time inputs, current-market pricing data, prospective model validation, audited actual expenditure, approved review policies, durable records, access controls, enterprise integration and monitoring.

## 19. Documentation and Project Evidence

### Business and technical documentation

| Resource | Purpose |
|---|---|
| [Business Workflow](docs/business-workflow.md) | Manager-operated cost estimation and expenditure review |
| [System Architecture](docs/system-architecture.md) | Analytical workflow and implementation structure |
| [Data and Financial Audit](docs/data-and-financial-audit.md) | Shipment identity, eligibility and financial reconciliation |
| [Model Evaluation](docs/model-evaluation.md) | Four evaluation strategies and regression benchmarks |
| [Risk and Explainability](docs/risk-and-explainability.md) | Investigation scoring and TreeSHAP interpretation |
| [Historical Comparison](docs/historical-comparison.md) | Earlier development and corrected analytical methodology |
| [Reproducibility](docs/reproducibility.md) | Environment and analytical regeneration instructions |
| [Reproducibility Manifest](docs/reproducibility-manifest.json) | Data, report and environment verification |
| [Model Artifact Manifest](docs/model-artifact-manifest.json) | Packaged model integrity evidence |
| [Changelog](CHANGELOG.md) | Development and implementation changes |

### Maintained analytical evidence

| Resource | Contents |
|---|---|
| [Source code](src/) | Authoritative data, models, risk and business implementation |
| [Analytical reports](reports/) | Reproduced predictions, metrics, risk and explainability |
| [Dashboard](dashboard/) | Streamlit interface and business workflow |
| [Automated tests](tests/) | Analytical and application verification |
| [Historical notebook](notebooks/01_data_understanding.ipynb) | Exploratory development provenance |

The original analytical audit was integrated at `d53ae4a`. The expanded business application subsequently passed 119 tests, and its cloud import fix was recorded at `982bfba`. Further repository maintenance is recorded through Git history.

### Dataset and licensing

Source: SCMS Delivery History Dataset, retained as the [historical project dataset](data/SCMS_Delivery_History_Dataset.csv).

See [LICENSE](LICENSE) for the repository license. Historical dataset rights and attribution are distinct from the license for the project implementation.

## Author

**Abhishek Kumar**

M.Tech — Operations Research and Data Analytics

Indian Institute of Technology Kharagpur

Data Analytics · Machine Learning · Operations Research · Supply Chain and Logistics Intelligence · Applied AI

[Professional Portfolio](https://abhishek-portfolio-sepia.vercel.app) · [GitHub](https://github.com/abhisarthak) · [LinkedIn](https://www.linkedin.com/in/abhisarthak25/)

The project was developed through an AI-assisted engineering workflow involving business problem formulation, analytical design, implementation, debugging, independent verification and documentation.

---

**From validated shipment records to explainable cost estimates and transparent expenditure investigations.**
