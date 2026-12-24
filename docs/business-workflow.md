# Logistics Cost Intelligence & Expenditure Review

## Business problem

Logistics managers need to estimate shipment expenditure,
compare recorded charges against expected costs, and
prioritize shipments requiring financial investigation.

## Business users

- Logistics and supply chain managers
- Procurement teams
- Finance and expenditure review teams
- Operations analysts

## Operational workflow

1. Enter shipment planning information.
2. Generate an estimate using the trained XGBoost model.
3. Confirm the estimate for the application session.
4. Enter actual freight and insurance expenditure.
5. Calculate financial variance.
6. Assess reference-based investigation priority.
7. Review recommended management actions.
8. Export the expenditure review as CSV.

## Operating modes

Historical demonstration:
Replay held-out historical shipments and reproduce
previously verified analytical results.

Custom shipment:
Modify operational inputs and generate exploratory
estimates using the existing trained temporal model.

## Verified historical case

Shipment: DN-3489
Destination: Nigeria
Transport: Air Charter
Weight: 935 kg

| Indicator | Result |
|---|---:|
| Estimated expenditure | $14,588.13 |
| Actual expenditure | $49,230.61 |
| Positive variance | $34,642.48 |
| Percentage variance | 237.47% |
| Investigation score | 96.38/100 |
| Review category | Critical |

The variance is an investigation indicator, not a
confirmed overcharge.

## Business impact evidence

Random holdout evaluation:

- 1,199 evaluated shipments.
- 157 high-priority and critical shipments.
- 86.91% potential reduction in detailed review workload.
- 69.79% of positive deviations captured in the priority set.
- Approximately $2.34 million in prioritized positive deviations.

## Illustrative management scenario

Assuming 30 minutes per detailed review and an analyst
hourly cost of $25:

- Conventional review: 599.5 hours.
- Prioritized review: 78.5 hours.
- Potential released capacity: 521 hours.
- Equivalent labor capacity value: $13,025.

These are hypothetical operational estimates, not
observed financial savings.

## Engineering verification

- Four trained model artifacts.
- Eight application pages.
- Four model evaluation strategies.
- Twelve reproducible analytical reports.
- 119 passing automated tests on macOS.

## Limitations

- Historical data covers 2007-2015.
- Current-market freight pricing is not validated.
- Temporal generalization is weaker than random evaluation.
- Prediction-time weight availability is not established.
- Risk scores are heuristic investigation priorities.
- SHAP explanations do not establish causality.
- Positive deviations are not confirmed recoverable costs.
- Confirmed estimates persist only within the application session.
- Invoice extraction and ERP integration are not implemented.
- Public hosting compatibility requires separate verification.

## Application launch

From the repository root:

    python -m streamlit run dashboard/app.py

Use the Shipment Cost Workspace for individual expenditure
reviews and the Business Impact Simulator for management
scenario analysis.
