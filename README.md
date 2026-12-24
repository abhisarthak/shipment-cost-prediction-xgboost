<!-- BUSINESS-SOLUTION-INTRO -->

# Logistics Cost Intelligence & Expenditure Review System

An end-to-end decision-support prototype for shipment cost
estimation, financial reconciliation, explainable risk
prioritization and management impact analysis.

## Business capabilities

- Generate shipment cost estimates using trained XGBoost models.
- Compare estimated and actual freight and insurance expenditure.
- Identify shipments requiring detailed financial investigation.
- Explain model predictions using TreeSHAP.
- Simulate operational workload and hypothetical financial impact.
- Export shipment reviews and business scenarios.

## Verified results

| Indicator | Result |
|---|---:|
| Raw shipment line items | 10,324 |
| Validated shipments | 5,991 |
| Reconciled historical expenditure | $69.78M |
| Random holdout R2 | 0.7280 |
| Random holdout MAE improvement | 58.39% |
| Unseen purchase order MAE improvement | 53.24% |
| Temporal holdout MAE improvement | 33.56% |
| Potential detailed review workload reduction | 86.91% |
| Positive deviations captured in priority set | 69.79% |
| Automated tests passed locally | 119 |

Review workload and deviation concentration figures refer
to the random holdout evaluation. They do not establish
realized financial savings.

## Run the application

Use Python 3.12 and the documented dependencies.

```bash
pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Select **Shipment Cost Workspace** for the interactive
business workflow or **Business Impact Simulator** for
management scenario analysis.

## Documentation

- [Business workflow](docs/business-workflow.md)
- [Model artifact manifest](docs/model-artifact-manifest.json)
- [System architecture](docs/system-architecture.md)
- [Model evaluation](docs/model-evaluation.md)
- [Reproducibility](docs/reproducibility.md)

This is a historical research and decision-support prototype,
not a validated contemporary freight quotation service.

---

# Global Shipment Cost Prediction & Risk Intelligence

An end-to-end machine learning and decision-support
framework for international logistics cost estimation,
financial reconciliation, shipment investigation,
and explainable risk prioritization.

**Python | XGBoost | Scikit-learn | TreeSHAP |
Streamlit | Plotly | Pytest**

## Executive Summary

International logistics teams must estimate shipment
costs, identify unusual expenditure, and prioritize
investigations under limited operational resources.

This project transforms historical SCMS delivery
records into a validated shipment-level analytical
system combining predictive modeling, financial
reconciliation, explainable AI, and risk intelligence.

### Key Results

| Metric | Verified Result |
|---|---:|
| Raw line items | 10,324 |
| Unique shipment groups | 7,030 |
| Validated shipments | 5,991 |
| Shipment coverage | 85.22% |
| Reconciled logistics expenditure | $69.78M |
| Historical insurance accounting correction | $460,354.85 |
| Model-validation comparisons | 24 |
| Random holdout R2 | 0.7280 |
| Random holdout MAE reduction | 58.39% |
| Unseen purchase order MAE reduction | 53.24% |
| Scenario-specific SHAP explanations | 4,497 |
| Automated tests | 67/67 |
| Reproduced analytical reports | 12/12 |

## Business Problem

The project addresses four analytical questions:

1. What is the expected logistics cost of a shipment?
2. Which shipments exhibit unusually high expenditure?
3. Which features influence predicted shipment costs?
4. How should limited investigation resources be allocated?

The system is a retrospective decision-support
prototype, not a production freight quotation service.

## Data Engineering and Financial Reconciliation

The original dataset contains 10,324 line items
and 33 columns.

Records are aggregated using ASN/DN shipment
identifiers. Freight and shipment weight are counted
once per shipment, while insurance is summed across
all associated line items.

The pipeline validates reference integrity, shipment
identity, positive weight, complete insurance,
and consistent shipment-level attributes.

| Financial Component | Amount |
|---|---:|
| Freight | $67,540,938.75 |
| Insurance | $2,239,504.64 |
| Total logistics expenditure | $69,780,443.39 |

Of 7,030 shipment groups, 5,991 satisfy the
eligibility requirements and 1,039 are excluded.

The corrected aggregation recovers $460,354.85
in previously omitted insurance expenditure across
the comparable historical population.

This is an accounting correction, not realized savings.

## System Architecture

```mermaid
flowchart TD
    A[Raw SCMS Dataset] --> B[Shipment Aggregation]
    B --> C[Financial and Data Validation]
    C --> D[Feature Engineering]
    D --> E[Four Validation Strategies]
    E --> F[Six Model Configurations]
    F --> G[Validation-Based Model Selection]
    G --> H[Held-Out Predictions]
    H --> I[Risk Intelligence]
    H --> J[TreeSHAP Explainability]
    I --> K[Analytical Reports]
    J --> K
    K --> L[Streamlit Dashboard]
```

## Machine Learning Methodology

The framework uses 20 original predictive features:
11 numerical and 9 categorical.

Preprocessing is fitted within the training pipeline.
Shipment identifiers, actual freight, insurance,
realized cost efficiency, and delivery outcomes
are excluded from predictive features.

Six model configurations are evaluated:

- Median baseline
- Ridge regression
- Random Forest
- XGBoost with direct cost target
- XGBoost with log-transformed target
- XGBoost with calibrated log-transformed target

Models are selected using validation MAE.
Held-out test partitions are reserved for evaluation.

## Model Evaluation

Four evaluation strategies examine different
generalization conditions.

| Scenario | Test Records | Selected Model | MAE | RMSE | R2 | MAE Reduction |
|---|---:|---|---:|---:|---:|---:|
| Random | 1,199 | XGBoost Log | $3,973.64 | $9,089.19 | 0.7280 | 58.39% |
| Purchase order grouped | 1,208 | XGBoost Direct | $3,794.91 | $6,852.10 | 0.7184 | 53.24% |
| Project grouped | 887 | XGBoost Log | $4,480.12 | $10,577.31 | 0.4006 | 40.46% |
| Temporal | 1,203 | XGBoost Log | $7,593.95 | $14,861.43 | 0.3813 | 33.56% |

MAE reduction is measured against the median
baseline within each evaluation scenario.

The temporal and project-grouped results demonstrate
that generalization is materially more difficult
than random holdout evaluation suggests.

## Risk Intelligence

The retrospective risk engine combines three
validation-reference percentile indicators:

- Actual logistics cost: 30%
- Actual cost per kilogram: 30%
- Positive prediction deviation: 40%

Positive deviation is defined as:

    max(0, actual cost - predicted cost)

### Random Holdout Business Case

| Indicator | Result |
|---|---:|
| Evaluated shipments | 1,199 |
| Positive cost deviations | $3,348,047.60 |
| High and critical priority shipments | 157 |
| Share of shipments prioritized | 13.09% |
| Positive deviations within priority shipments | $2,336,765.70 |
| Share of positive deviations captured | 69.79% |
| Deviation concentration ratio | 5.33x |

The prioritization framework concentrates
investigation attention on a smaller population
of shipments with substantial cost deviations.

Prediction deviations may reflect model error,
legitimate operational differences, or unusual costs.
They are not confirmed financial losses or savings.

## Explainable AI

Native XGBoost TreeSHAP contributions provide
global feature importance and local explanations.

One-hot encoded contributions are aggregated
back to their original feature groups.

The framework generates 4,497 scenario-specific
shipment explanations across four test populations.

Shipment weight is the leading feature in all
four selected models.

Log-target SHAP contributions are interpreted in
log1p(USD) space rather than directly as dollar values.

Numerical additivity and prediction reconstruction
are verified through automated tests.

## Sensitivity Analysis

The framework evaluates:

- Model performance with and without shipment weight
- Alternative risk-scoring weights
- Stability of high-priority shipment selections

Removing shipment weight increases validation MAE
by approximately 1.35% to 12.02%, depending on
the model and evaluation scenario.

## Interactive Dashboard

The Streamlit application contains six pages:

1. Executive Overview
2. Model Evaluation
3. Risk Intelligence
4. Shipment Investigation
5. SHAP Explainability
6. Sensitivity & Methodology

All pages support four evaluation scenarios.
The dashboard includes investigation filters,
shipment-level explanations, and CSV exports.

It consumes verified analytical reports rather
than providing live model inference.

## Installation

Python 3.12 is recommended.

The application has been verified on macOS ARM64
using Python 3.12.14 and 3.12.16.

```bash
git clone https://github.com/abhisarthak/shipment-cost-prediction-xgboost.git

cd shipment-cost-prediction-xgboost

conda env create -f environment.yml

conda activate shipment-intelligence

python -m pip check
```

The Conda configuration includes llvm-openmp,
which is required by the XGBoost native library
on the verified macOS environment.

## Run the Dashboard

Precomputed analytical reports are included.

```bash
python -m streamlit run dashboard/app.py
```

## Reproduce the Complete Pipeline

```bash
python -m src.data_pipeline
python -m src.benchmark
python -m src.sensitivity
python -m src.risk
python -m src.explainability
python -m pytest tests/ -v
```

## Reproducibility and Quality Assurance

The complete pipeline was regenerated from the raw
dataset in an isolated Git worktree using a clean
Python environment.

- 12 of 12 analytical reports reproduced.
- 67 of 67 automated tests passed.
- Numerical comparison used rtol=1e-5 and atol=1e-4.
- Runtime columns were excluded from comparison.

The 67-test suite covers data engineering,
financial reconciliation, model integrity,
risk scoring, SHAP reconstruction, and dashboard
functionality.

See the reproducibility manifest for dataset
fingerprints, report fingerprints, dependency
versions, and verification evidence.

## Repository Structure

```text
data/          Raw dataset
src/           Authoritative analytical pipeline
tests/         Automated verification
reports/       Reproduced analytical outputs
dashboard/     Streamlit application
notebooks/     Historical exploratory implementation
docs/          Technical documentation
images/        Historical visual artifacts
```

## Technical Documentation

- [System Architecture](docs/system-architecture.md)
- [Data and Financial Audit](docs/data-and-financial-audit.md)
- [Model Evaluation](docs/model-evaluation.md)
- [Risk and Explainability](docs/risk-and-explainability.md)
- [Historical Comparison](docs/historical-comparison.md)
- [Reproducibility](docs/reproducibility.md)
- [Verification Manifest](docs/reproducibility-manifest.json)
- [Changelog](CHANGELOG.md)

## Limitations

- Historical SCMS records do not represent current
  freight market conditions.
- Eligibility filtering introduces selection bias.
- Pre-dispatch availability of shipment weight
  has not been established.
- Temporal splitting uses scheduled delivery dates,
  not verified prediction timestamps.
- Model predictions exhibit scenario-dependent
  aggregate bias.
- Risk scores are heuristic investigation priorities,
  not calibrated probabilities.
- SHAP explanations describe model behavior,
  not causal relationships.
- Scenario test populations may overlap.
- Cross-platform reproducibility remains unverified.
- The historical notebook and legacy dashboard CSV
  are retained for provenance, not current evaluation.

## Author

Abhishek Kumar

M.Tech - Operations Research and Data Analytics

Indian Institute of Technology Kharagpur

## License

See the repository LICENSE file.
