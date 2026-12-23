# System Architecture

## Analytical Modules

| Module | Responsibility |
|---|---|
| src/data_pipeline.py | Shipment aggregation and validation |
| src/features.py | Predictive feature construction |
| src/splits.py | Random, grouped and temporal partitions |
| src/models.py | Preprocessing, estimators and target transformations |
| src/metrics.py | Regression and aggregate financial metrics |
| src/benchmark.py | Model selection and held-out evaluation |
| src/sensitivity.py | Shipment-weight ablation |
| src/risk.py | Percentile scoring and investigation ranking |
| src/explainability.py | Native TreeSHAP and reconstruction |
| dashboard/app.py | Interactive decision-support application |

## Data Flow

Raw CSV -> validated shipments -> features ->
training/validation/test partitions -> model selection ->
test predictions -> risk and SHAP reports -> dashboard.

Preprocessing is fitted using training data.
Model selection uses validation MAE.

Generated processed datasets and trained model artifacts
are excluded from version control and can be regenerated.

The dashboard reads precomputed analytical reports.
No live prediction API or database is required.

The modular src implementation is authoritative.
The original notebook and legacy dashboard CSV are
historical artifacts.
