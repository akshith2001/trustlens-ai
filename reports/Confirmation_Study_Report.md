# Confirmation Study: Routing Findings on Unseen Data

Preregistered in [`docs/preregistration_confirmation.md`](../docs/preregistration_confirmation.md) before this run. Retrospective routing evidence only; it says nothing about human reviewer performance.

## Verdicts

| ID | Hypothesis | Eligible-cell counts (worse / no clear / better) | Result |
|---|---|---|---|
| H1 | The equal-weight composite routes fewer errors than confidence | 15 / 8 / 2 | **Not confirmed** |
| H2 | The OOD-first gate routes fewer errors than confidence | 23 / 0 / 2 | **Not confirmed** |
| H3 | The learned router is not clearly better than confidence | 4 / 14 / 7 | **Not confirmed** |
| H4 | H1 holds for every primary model, not just the forest | calibrated_forest: 7 / 1 / 0; logistic: 0 / 7 / 2; uncalibrated_boosting: 8 / 0 / 0 | **Not confirmed** |

## All cells (error capture at 20%)

Differences are router capture minus confidence capture, with 95% t-intervals across 10 repeats. Cells with fewer than 20 test errors per repeat are marked ineligible and excluded from the verdicts.

| Dataset | Model | Condition | Errors | Eligible | Confidence | Composite Δ (CI) | OOD gate Δ (CI) | Learned Δ (CI) |
|---|---|---|---:|---|---:|---|---|---|
| synthetic_confirm_imbalanced | calibrated_forest | in_distribution | 86 | yes | 0.644 | -0.185 [-0.222, -0.147] | -0.088 [-0.115, -0.061] | -0.013 [-0.035, +0.009] |
| synthetic_confirm_imbalanced | calibrated_forest | covariate_shift | 213 | yes | 0.617 | -0.162 [-0.183, -0.141] | -0.211 [-0.273, -0.148] | -0.005 [-0.029, +0.019] |
| synthetic_confirm_imbalanced | calibrated_forest | measurement_noise | 127 | yes | 0.516 | -0.124 [-0.157, -0.090] | -0.149 [-0.186, -0.111] | -0.005 [-0.020, +0.011] |
| synthetic_confirm_imbalanced | logistic | in_distribution | 138 | yes | 0.470 | -0.022 [-0.044, +0.000] | -0.045 [-0.063, -0.028] | +0.091 [+0.056, +0.127] |
| synthetic_confirm_imbalanced | logistic | covariate_shift | 300 | yes | 0.493 | +0.008 [-0.010, +0.026] | -0.157 [-0.202, -0.113] | +0.087 [+0.066, +0.107] |
| synthetic_confirm_imbalanced | logistic | measurement_noise | 153 | yes | 0.418 | +0.013 [-0.017, +0.044] | -0.068 [-0.096, -0.041] | +0.074 [+0.043, +0.106] |
| synthetic_confirm_imbalanced | uncalibrated_boosting | in_distribution | 78 | yes | 0.624 | -0.187 [-0.242, -0.133] | -0.044 [-0.076, -0.011] | -0.004 [-0.023, +0.014] |
| synthetic_confirm_imbalanced | uncalibrated_boosting | covariate_shift | 183 | yes | 0.605 | -0.146 [-0.185, -0.107] | -0.205 [-0.300, -0.111] | +0.006 [-0.001, +0.013] |
| synthetic_confirm_imbalanced | uncalibrated_boosting | measurement_noise | 118 | yes | 0.533 | -0.125 [-0.162, -0.088] | -0.165 [-0.206, -0.125] | -0.003 [-0.019, +0.014] |
| synthetic_confirm_nonlinear | calibrated_forest | in_distribution | 172 | yes | 0.400 | -0.159 [-0.188, -0.130] | -0.069 [-0.082, -0.056] | -0.001 [-0.014, +0.012] |
| synthetic_confirm_nonlinear | calibrated_forest | covariate_shift | 589 | yes | 0.316 | -0.057 [-0.092, -0.023] | -0.057 [-0.082, -0.031] | -0.001 [-0.016, +0.013] |
| synthetic_confirm_nonlinear | calibrated_forest | measurement_noise | 218 | yes | 0.323 | -0.067 [-0.086, -0.048] | -0.088 [-0.111, -0.065] | -0.000 [-0.019, +0.018] |
| synthetic_confirm_nonlinear | logistic | in_distribution | 266 | yes | 0.300 | -0.010 [-0.028, +0.007] | -0.021 [-0.036, -0.005] | -0.013 [-0.030, +0.005] |
| synthetic_confirm_nonlinear | logistic | covariate_shift | 879 | yes | 0.219 | +0.023 [+0.015, +0.032] | +0.023 [+0.016, +0.031] | +0.008 [+0.001, +0.015] |
| synthetic_confirm_nonlinear | logistic | measurement_noise | 284 | yes | 0.266 | +0.006 [-0.013, +0.026] | -0.036 [-0.060, -0.012] | +0.011 [-0.012, +0.033] |
| synthetic_confirm_nonlinear | uncalibrated_boosting | in_distribution | 185 | yes | 0.403 | -0.146 [-0.171, -0.121] | -0.070 [-0.090, -0.050] | -0.004 [-0.015, +0.008] |
| synthetic_confirm_nonlinear | uncalibrated_boosting | covariate_shift | 621 | yes | 0.297 | -0.050 [-0.071, -0.028] | -0.053 [-0.072, -0.035] | -0.010 [-0.018, -0.001] |
| synthetic_confirm_nonlinear | uncalibrated_boosting | measurement_noise | 234 | yes | 0.325 | -0.058 [-0.091, -0.025] | -0.087 [-0.103, -0.070] | +0.004 [-0.007, +0.016] |
| digits_odd_vs_even | calibrated_forest | in_distribution | 10 | no | 0.978 | -0.307 [-0.414, -0.200] | -0.072 [-0.138, -0.006] | -0.062 [-0.122, -0.002] |
| digits_odd_vs_even | calibrated_forest | covariate_shift | 135 | yes | 0.695 | -0.021 [-0.072, +0.031] | -0.172 [-0.256, -0.088] | -0.047 [-0.090, -0.003] |
| digits_odd_vs_even | calibrated_forest | measurement_noise | 23 | yes | 0.809 | -0.355 [-0.433, -0.277] | -0.221 [-0.296, -0.146] | -0.129 [-0.208, -0.051] |
| digits_odd_vs_even | logistic | in_distribution | 30 | yes | 0.703 | +0.049 [-0.032, +0.129] | -0.080 [-0.135, -0.025] | +0.237 [+0.189, +0.285] |
| digits_odd_vs_even | logistic | covariate_shift | 178 | yes | 0.434 | +0.158 [+0.121, +0.194] | +0.045 [+0.014, +0.076] | +0.125 [+0.090, +0.160] |
| digits_odd_vs_even | logistic | measurement_noise | 50 | yes | 0.584 | +0.020 [-0.031, +0.071] | -0.172 [-0.222, -0.123] | +0.191 [+0.152, +0.231] |
| digits_odd_vs_even | uncalibrated_boosting | in_distribution | 6 | no | 1.000 | -0.307 [-0.421, -0.193] | +0.000 [+0.000, +0.000] | -0.013 [-0.041, +0.016] |
| digits_odd_vs_even | uncalibrated_boosting | covariate_shift | 103 | yes | 0.793 | -0.081 [-0.135, -0.027] | -0.228 [-0.308, -0.147] | -0.107 [-0.164, -0.050] |
| digits_odd_vs_even | uncalibrated_boosting | measurement_noise | 22 | yes | 0.850 | -0.349 [-0.432, -0.266] | -0.188 [-0.248, -0.128] | -0.070 [-0.161, +0.021] |

## Descriptive summary by primary model (eligible cells)

Counts of worse / no clear difference / better versus confidence. This breakdown is descriptive and was not a preregistered test except for the composite (H4).

| Primary model | Composite | OOD gate | Learned router |
|---|---|---|---|
| calibrated_forest | 7 / 1 / 0 | 8 / 0 / 0 | 2 / 6 / 0 |
| logistic | 0 / 7 / 2 | 7 / 0 / 2 | 0 / 2 / 7 |
| uncalibrated_boosting | 8 / 0 / 0 | 8 / 0 / 0 | 2 / 6 / 0 |

## Interpretation (written after the run)

No hypothesis met its preregistered rule, so none of the v0.5.1 exploratory findings is confirmed as stated. The failures are informative rather than noisy. They divide cleanly by the primary model.

With the calibrated random forest and gradient boosting, confidence remained the best router. The equal-weight composite was clearly worse in 15 of 16 eligible cells and the OOD-first gate in all 16. The learned router never clearly beat confidence. This replicates the v0.5.x pattern on unseen data for strong models.

With logistic regression, which is misspecified on the nonlinear and digits tasks, the picture reverses. The learned router was clearly better than confidence in 7 of 9 eligible cells, by up to 24 percentage points, and the composite was never clearly worse. When the primary model fits the data poorly, its confidence is a weaker error signal, and disagreement with more flexible models carries error information that confidence misses.

The revised claim is therefore conditional: blending reliability signals adds little for well-fitting models but can add substantial value for constrained or misspecified ones. This matters for governance, because regulated settings often prefer simple, interpretable models such as logistic regression, which is exactly where the extra signals helped. This interpretation was formed after seeing the results and needs its own preregistered test, for example by varying model capacity systematically.

The OOD-first gate was clearly worse in 23 of 25 eligible cells across all models. The finding that individual OOD flags should not consume the review budget is the most robust result here, even though H2's strict 'better in none' rule was missed by two logistic covariate-shift cells.


## Deviations from the preregistration

- None.
