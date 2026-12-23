# Risk Intelligence and Explainability

## Risk Methodology

Residual = actual cost - predicted cost.

Positive deviation = max(0, residual).

Cost efficiency = actual cost / shipment weight.

Empirical percentile ranks are calculated relative
to each scenario's validation reference population.

Risk score:

    R = 0.30 * cost_percentile
      + 0.30 * efficiency_percentile
      + 0.40 * positive_deviation_percentile

Zero positive deviation receives zero deviation
percentile.

Risk categories:

- Critical: R >= 0.90
- High: 0.75 <= R < 0.90
- Medium: 0.50 <= R < 0.75
- Low: R < 0.50

High and critical shipments form the priority queue.

Dual high exposure identifies shipments meeting
both validation-reference 90th percentile
cost and cost-per-kilogram thresholds.

## Risk Results

| Scenario | Priority Shipments | Positive Deviations | Priority Deviations |
|---|---:|---:|---:|
| Random | 157 | $3.35M | $2.34M |
| Purchase order | 137 | $1.84M | $1.15M |
| Project | 112 | $2.94M | $2.22M |
| Temporal | 112 | $5.83M | $2.52M |

Scenario populations may overlap and should not
be added as unique business exposure.

Risk scores are retrospective heuristics,
not calibrated event probabilities.

## Risk Sensitivity

Default, equal-weight, cost-emphasis and
deviation-emphasis configurations are evaluated.

Jaccard similarity measures overlap between
alternative and default priority sets.

Because the score directly includes positive
deviation, concentration of positive deviations
is descriptive, not independent validation of
anomaly detection accuracy.

## TreeSHAP

Native XGBoost contribution predictions are
aggregated from transformed features to original
feature groups.

Base value plus feature contributions reconstructs
the raw model output within numerical tolerances.

Log models are explained in log1p(USD) space.
Direct models are explained in USD before clipping.

4,497 scenario-specific explanations are generated.

Maximum monetary reconstruction discrepancy
across the four scenarios is below $0.83.

SHAP values explain model behavior, not causality.
