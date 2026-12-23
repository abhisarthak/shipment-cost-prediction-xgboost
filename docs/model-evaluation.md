# Model Evaluation

## Feature Engineering

Twenty original features are used:
11 numerical and 9 categorical.

Numerical features describe shipment weight,
commercial value, pack quantity, line-item count,
product diversity, manufacturing-site diversity,
subclassification diversity and scheduled dates.

Categorical features describe country, management,
fulfillment, INCO terms, shipment mode, vendor,
product group, manufacturing site and subclassification.

Preprocessing uses numerical median imputation,
standardization, categorical imputation and
one-hot encoding with unknown-category handling.

## Validation Strategies

| Scenario | Train | Validation | Test |
|---|---:|---:|---:|
| Random | 3594 | 1198 | 1199 |
| Purchase order grouped | 3594 | 1189 | 1208 |
| Project grouped | 3865 | 1239 | 887 |
| Temporal | 3594 | 1194 | 1203 |

Grouped splitting isolates the specified grouping key.
Temporal splitting uses scheduled delivery dates
and guards against crossing date ranges.

Random seed: 42.

## Model Configurations

Median baseline, Ridge, Random Forest,
XGBoost Direct, XGBoost Log, XGBoost Calibrated Log.

XGBoost uses 500 estimators, learning rate 0.05,
maximum depth 6, subsample 0.8,
column subsample 0.8 and squared-error objective.

Log models learn log1p(cost) and predictions
are transformed back using expm1.

Calibrated log models estimate a smearing factor
on a separate training calibration subset.

## Evaluation Metrics

- MAE = mean absolute prediction error.
- RMSE = square root of mean squared prediction error.
- R2 = 1 - residual sum of squares / total sum of squares.
- WAPE = 100 * sum absolute errors / sum absolute actuals.
- Bias = mean(predicted - actual).
- Aggregate error = 100 * (predicted total - actual total)
  / absolute actual total.
- MAE reduction = 100 * (1 - model MAE / baseline MAE).

## Findings

| Scenario | MAE | R2 | WAPE | Aggregate Error |
|---|---:|---:|---:|---:|
| Random | 3973.64 | 0.7280 | 32.64% | -13.24% |
| Purchase order | 3794.91 | 0.7184 | 35.20% | 6.95% |
| Project | 4480.12 | 0.4006 | 47.21% | -22.53% |
| Temporal | 7593.95 | 0.3813 | 53.42% | -14.76% |

The calibrated configurations were not selected
by validation MAE.

The calibration comparison also changes the model
training sample size, limiting causal interpretation
of the calibration effect.

Weight ablation increases validation MAE by
1.35% to 12.02%.

The temporal test population exhibits substantial
target-distribution shift relative to training.

Full numerical evidence is available in reports/.
