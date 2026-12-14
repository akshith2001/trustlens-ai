# Generalisation Study: Capacity-Dependent Routing (G1–G4)

Preregistered in [`docs/preregistration_generalisation.md`](../docs/preregistration_generalisation.md) before this run. Retrospective routing evidence only.

## Verdicts

| ID | Hypothesis | Evidence | Result |
|---|---|---|---|
| G1 | Learned-router gain falls as boosting capacity rises | ρ < 0 in 7 of 8 groups; sign-test p = 0.0352 | **Confirmed** |
| G2 | Misfit gap predicts learned-router gain | pooled ρ = +0.622, permutation p = 0.0001; within datasets: digits_low_vs_high +0.70, synthetic_general_a +0.65, synthetic_general_b +0.28 | **Confirmed** |
| G3 | The adaptive router is safe | clearly worse in 0 of 59 cells | **Confirmed** |
| G4 | The adaptive router helps | clearly better in 12 of 59 cells | **Not confirmed** |

## All cells (error capture at 20%)

Gains are router capture minus confidence capture, with 95% t-intervals across 8 repeats. 'Adaptive chose learned' counts the repeats in which the calibration-only policy picked the learned router.

| Dataset | Condition | Model | Misfit gap | Errors | Eligible | Confidence | Learned gain (CI) | Adaptive gain (CI) | Adaptive chose learned |
|---|---|---|---:|---:|---|---:|---|---|---:|
| synthetic_general_a | in_distribution | boosting_capacity_1 | +0.1024 | 261 | yes | 0.329 | +0.022 [-0.009, +0.053] | +0.021 [-0.010, +0.052] | 6 |
| synthetic_general_a | covariate_shift | boosting_capacity_1 | +0.0807 | 696 | yes | 0.208 | +0.086 [+0.063, +0.109] | +0.082 [+0.051, +0.113] | 7 |
| synthetic_general_a | measurement_noise | boosting_capacity_1 | +0.1024 | 274 | yes | 0.304 | +0.020 [-0.002, +0.043] | +0.021 [-0.001, +0.043] | 6 |
| synthetic_general_a | in_distribution | boosting_capacity_2 | +0.0567 | 204 | yes | 0.345 | +0.005 [-0.013, +0.023] | +0.000 [-0.013, +0.014] | 2 |
| synthetic_general_a | covariate_shift | boosting_capacity_2 | +0.0407 | 710 | yes | 0.268 | -0.008 [-0.018, +0.002] | -0.005 [-0.015, +0.006] | 5 |
| synthetic_general_a | measurement_noise | boosting_capacity_2 | +0.0567 | 231 | yes | 0.319 | -0.002 [-0.017, +0.012] | -0.001 [-0.002, +0.001] | 2 |
| synthetic_general_a | in_distribution | boosting_capacity_3 | +0.0299 | 172 | yes | 0.411 | -0.002 [-0.013, +0.008] | -0.002 [-0.006, +0.003] | 3 |
| synthetic_general_a | covariate_shift | boosting_capacity_3 | +0.0219 | 600 | yes | 0.322 | -0.018 [-0.029, -0.007] | -0.011 [-0.024, +0.002] | 4 |
| synthetic_general_a | measurement_noise | boosting_capacity_3 | +0.0299 | 205 | yes | 0.354 | -0.001 [-0.019, +0.017] | -0.008 [-0.018, +0.002] | 3 |
| synthetic_general_a | in_distribution | boosting_capacity_4 | +0.0036 | 133 | yes | 0.459 | +0.002 [-0.014, +0.017] | -0.001 [-0.003, +0.001] | 2 |
| synthetic_general_a | covariate_shift | boosting_capacity_4 | +0.0035 | 479 | yes | 0.365 | -0.011 [-0.020, -0.003] | -0.004 [-0.012, +0.005] | 1 |
| synthetic_general_a | measurement_noise | boosting_capacity_4 | +0.0036 | 192 | yes | 0.387 | -0.003 [-0.017, +0.011] | -0.004 [-0.012, +0.005] | 2 |
| synthetic_general_a | in_distribution | boosting_capacity_5 | +0.0071 | 129 | yes | 0.490 | +0.000 [-0.015, +0.015] | -0.000 [-0.004, +0.003] | 2 |
| synthetic_general_a | covariate_shift | boosting_capacity_5 | +0.0123 | 458 | yes | 0.404 | -0.022 [-0.045, +0.001] | -0.003 [-0.011, +0.006] | 3 |
| synthetic_general_a | measurement_noise | boosting_capacity_5 | +0.0071 | 187 | yes | 0.394 | -0.007 [-0.024, +0.010] | +0.003 [-0.004, +0.009] | 2 |
| synthetic_general_a | in_distribution | logistic | +0.0750 | 237 | yes | 0.300 | +0.072 [+0.044, +0.099] | +0.072 [+0.044, +0.099] | 8 |
| synthetic_general_a | covariate_shift | logistic | +0.0547 | 737 | yes | 0.262 | +0.029 [+0.010, +0.047] | +0.024 [+0.002, +0.045] | 6 |
| synthetic_general_a | measurement_noise | logistic | +0.0750 | 260 | yes | 0.309 | +0.041 [+0.018, +0.065] | +0.041 [+0.018, +0.065] | 8 |
| synthetic_general_a | in_distribution | forest_depth_full | +0.0078 | 144 | yes | 0.469 | -0.001 [-0.029, +0.028] | -0.003 [-0.018, +0.013] | 6 |
| synthetic_general_a | covariate_shift | forest_depth_full | +0.0065 | 470 | yes | 0.374 | -0.018 [-0.039, +0.003] | -0.017 [-0.037, +0.004] | 6 |
| synthetic_general_a | measurement_noise | forest_depth_full | +0.0078 | 186 | yes | 0.377 | -0.018 [-0.033, -0.003] | -0.011 [-0.026, +0.004] | 6 |
| synthetic_general_b | in_distribution | boosting_capacity_1 | +0.1017 | 248 | yes | 0.330 | +0.039 [+0.018, +0.061] | +0.039 [+0.018, +0.061] | 8 |
| synthetic_general_b | covariate_shift | boosting_capacity_1 | +0.1137 | 498 | yes | 0.455 | -0.001 [-0.022, +0.020] | -0.005 [-0.022, +0.011] | 3 |
| synthetic_general_b | measurement_noise | boosting_capacity_1 | +0.1017 | 248 | yes | 0.313 | +0.003 [-0.011, +0.017] | +0.003 [-0.011, +0.017] | 8 |
| synthetic_general_b | in_distribution | boosting_capacity_2 | +0.0556 | 157 | yes | 0.459 | +0.007 [-0.007, +0.021] | +0.002 [-0.010, +0.014] | 2 |
| synthetic_general_b | covariate_shift | boosting_capacity_2 | +0.0607 | 305 | yes | 0.484 | -0.003 [-0.029, +0.023] | -0.008 [-0.031, +0.015] | 3 |
| synthetic_general_b | measurement_noise | boosting_capacity_2 | +0.0556 | 180 | yes | 0.378 | +0.004 [-0.017, +0.024] | +0.004 [-0.014, +0.022] | 2 |
| synthetic_general_b | in_distribution | boosting_capacity_3 | +0.0183 | 114 | yes | 0.538 | +0.007 [-0.014, +0.029] | +0.001 [-0.004, +0.006] | 3 |
| synthetic_general_b | covariate_shift | boosting_capacity_3 | +0.0206 | 233 | yes | 0.551 | -0.006 [-0.032, +0.021] | -0.003 [-0.015, +0.009] | 2 |
| synthetic_general_b | measurement_noise | boosting_capacity_3 | +0.0183 | 154 | yes | 0.430 | -0.002 [-0.010, +0.006] | -0.001 [-0.008, +0.006] | 3 |
| synthetic_general_b | in_distribution | boosting_capacity_4 | +0.0014 | 90 | yes | 0.621 | -0.012 [-0.037, +0.012] | -0.013 [-0.035, +0.009] | 3 |
| synthetic_general_b | covariate_shift | boosting_capacity_4 | +0.0007 | 196 | yes | 0.608 | +0.006 [-0.021, +0.033] | -0.002 [-0.027, +0.022] | 3 |
| synthetic_general_b | measurement_noise | boosting_capacity_4 | +0.0014 | 140 | yes | 0.461 | +0.001 [-0.012, +0.015] | -0.001 [-0.007, +0.004] | 3 |
| synthetic_general_b | in_distribution | boosting_capacity_5 | +0.0058 | 80 | yes | 0.602 | +0.002 [-0.012, +0.017] | -0.002 [-0.009, +0.005] | 3 |
| synthetic_general_b | covariate_shift | boosting_capacity_5 | +0.0054 | 189 | yes | 0.595 | -0.001 [-0.037, +0.036] | +0.002 [-0.025, +0.029] | 3 |
| synthetic_general_b | measurement_noise | boosting_capacity_5 | +0.0058 | 137 | yes | 0.499 | -0.006 [-0.022, +0.009] | -0.007 [-0.021, +0.007] | 3 |
| synthetic_general_b | in_distribution | logistic | +0.0814 | 191 | yes | 0.363 | +0.203 [+0.181, +0.226] | +0.203 [+0.181, +0.226] | 8 |
| synthetic_general_b | covariate_shift | logistic | +0.0825 | 542 | yes | 0.335 | +0.221 [+0.198, +0.245] | +0.221 [+0.198, +0.245] | 8 |
| synthetic_general_b | measurement_noise | logistic | +0.0814 | 210 | yes | 0.336 | +0.126 [+0.098, +0.155] | +0.126 [+0.098, +0.155] | 8 |
| synthetic_general_b | in_distribution | forest_depth_full | +0.0029 | 97 | yes | 0.616 | +0.006 [-0.009, +0.020] | +0.001 [-0.010, +0.013] | 5 |
| synthetic_general_b | covariate_shift | forest_depth_full | +0.0038 | 244 | yes | 0.548 | +0.026 [-0.000, +0.053] | +0.014 [-0.009, +0.038] | 4 |
| synthetic_general_b | measurement_noise | forest_depth_full | +0.0029 | 138 | yes | 0.475 | +0.004 [-0.017, +0.025] | -0.003 [-0.020, +0.014] | 5 |
| digits_low_vs_high | in_distribution | boosting_capacity_1 | +0.1920 | 92 | yes | 0.354 | +0.045 [-0.002, +0.091] | +0.034 [-0.015, +0.084] | 6 |
| digits_low_vs_high | covariate_shift | boosting_capacity_1 | +0.1629 | 396 | yes | 0.215 | +0.071 [+0.041, +0.101] | +0.048 [+0.003, +0.092] | 4 |
| digits_low_vs_high | measurement_noise | boosting_capacity_1 | +0.1920 | 106 | yes | 0.332 | +0.007 [-0.025, +0.040] | +0.002 [-0.028, +0.032] | 6 |
| digits_low_vs_high | in_distribution | boosting_capacity_2 | +0.0858 | 37 | yes | 0.583 | +0.080 [-0.015, +0.176] | +0.026 [-0.035, +0.088] | 5 |
| digits_low_vs_high | covariate_shift | boosting_capacity_2 | +0.0642 | 304 | yes | 0.289 | +0.058 [+0.041, +0.075] | +0.046 [+0.018, +0.075] | 6 |
| digits_low_vs_high | measurement_noise | boosting_capacity_2 | +0.0858 | 62 | yes | 0.491 | +0.002 [-0.042, +0.046] | +0.002 [-0.027, +0.032] | 5 |
| digits_low_vs_high | in_distribution | boosting_capacity_3 | +0.0232 | 20 | no | 0.865 | +0.004 [-0.037, +0.044] | -0.003 [-0.035, +0.028] | 3 |
| digits_low_vs_high | covariate_shift | boosting_capacity_3 | +0.0264 | 240 | yes | 0.360 | +0.015 [-0.013, +0.043] | +0.006 [-0.010, +0.022] | 3 |
| digits_low_vs_high | measurement_noise | boosting_capacity_3 | +0.0232 | 38 | yes | 0.656 | -0.068 [-0.167, +0.032] | -0.034 [-0.082, +0.014] | 3 |
| digits_low_vs_high | in_distribution | boosting_capacity_4 | -0.0004 | 10 | no | 0.955 | -0.032 [-0.088, +0.023] | +0.000 [+0.000, +0.000] | 0 |
| digits_low_vs_high | covariate_shift | boosting_capacity_4 | -0.0022 | 176 | yes | 0.486 | -0.069 [-0.139, +0.000] | -0.025 [-0.085, +0.035] | 1 |
| digits_low_vs_high | measurement_noise | boosting_capacity_4 | -0.0004 | 23 | yes | 0.801 | -0.124 [-0.174, -0.074] | +0.000 [+0.000, +0.000] | 0 |
| digits_low_vs_high | in_distribution | boosting_capacity_5 | +0.0003 | 10 | no | 0.967 | -0.047 [-0.104, +0.010] | +0.000 [+0.000, +0.000] | 0 |
| digits_low_vs_high | covariate_shift | boosting_capacity_5 | -0.0007 | 168 | yes | 0.503 | -0.093 [-0.167, -0.018] | -0.028 [-0.094, +0.038] | 1 |
| digits_low_vs_high | measurement_noise | boosting_capacity_5 | +0.0003 | 23 | yes | 0.811 | -0.096 [-0.161, -0.032] | +0.000 [+0.000, +0.000] | 0 |
| digits_low_vs_high | in_distribution | logistic | +0.0591 | 39 | yes | 0.572 | +0.297 [+0.257, +0.338] | +0.297 [+0.257, +0.338] | 8 |
| digits_low_vs_high | covariate_shift | logistic | +0.0505 | 204 | yes | 0.407 | -0.023 [-0.063, +0.016] | -0.023 [-0.063, +0.016] | 8 |
| digits_low_vs_high | measurement_noise | logistic | +0.0591 | 63 | yes | 0.467 | +0.264 [+0.197, +0.331] | +0.264 [+0.197, +0.331] | 8 |
| digits_low_vs_high | in_distribution | forest_depth_full | +0.0054 | 12 | no | 0.939 | -0.062 [-0.134, +0.010] | +0.000 [+0.000, +0.000] | 0 |
| digits_low_vs_high | covariate_shift | forest_depth_full | +0.0144 | 257 | yes | 0.391 | +0.011 [+0.000, +0.023] | +0.000 [+0.000, +0.000] | 0 |
| digits_low_vs_high | measurement_noise | forest_depth_full | +0.0054 | 24 | yes | 0.773 | -0.119 [-0.181, -0.057] | +0.000 [+0.000, +0.000] | 0 |

## Interpretation (written after the run)

Three of four offline hypotheses were confirmed. The capacity effect found for random forests also holds for gradient boosting (G1: negative trend in 7 of 8 groups). The misfit gap, a measure computed only from calibration data, predicts when extra signals help (G2: pooled ρ = +0.62, p = 0.0001; positive within all three datasets). It replaces balanced accuracy, which failed as a measure of fit in v0.7.0.

The adaptive router was never clearly worse than confidence in 59 eligible cells (G3). It was clearly better in 12 (20%), short of the preregistered 25% (G4). A descriptive breakdown, done after the run, explains the miss. The learned router was clearly better in 13 cells and clearly worse in 7. The adaptive policy kept 12 of those 13 wins and none of the 7 losses, and its mean gain over confidence (+0.023) exceeded the learned router's (+0.018). Most eligible cells use flexible models, where no gain is available, so a 25% bar across all cells was too high a threshold for a policy whose job is to act only where it helps. The gains came from logistic regression and the two shallowest boosting rungs.

Together with v0.7.0, this supports a capacity-aware routing policy that can be chosen from calibration data alone: use the learned combination of reliability signals when the calibration split says it helps, and confidence otherwise. The credit-domain test of this pattern (G5) runs in continuous integration and is reported separately.


## Deviations from the preregistration

- None.
