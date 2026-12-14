# Capacity Study: Do Extra Reliability Signals Help Weaker Models More?

Preregistered in [`docs/preregistration_capacity.md`](../docs/preregistration_capacity.md) before this run. Retrospective routing evidence only.

![Learned-router gain by forest depth](../figures/capacity_gain.png)

## Verdicts

| ID | Hypothesis | Evidence | Result |
|---|---|---|---|
| C1 | Gain falls as forest depth rises | ρ < 0 in 9 of 9 groups; sign-test p = 0.0020 | **Confirmed** |
| C2 | Gain is larger when the primary model fits worse | ρ = -0.112 over 52 cells; permutation p = 0.2181 | **Not confirmed** |
| C3 | At depth 1, the learned router beats confidence | above 0 in 8 of 9 depth-1 cells | **Confirmed** |
| C4 | At unlimited depth, the learned router does not beat confidence | above 0 in 0 of 8 unlimited-depth cells | **Confirmed** |

## All cells (error capture at 20%)

Gain is learned-router capture minus confidence capture, with a 95% t-interval across 10 repeats.

| Dataset | Condition | Model | Balanced accuracy | Errors | Eligible | Confidence | Learned gain (CI) | Composite Δ | OOD gate Δ |
|---|---|---|---:|---:|---|---:|---|---:|---:|
| synthetic_capacity_clusters | in_distribution | forest_depth_1 | 0.729 | 217 | yes | 0.319 | +0.017 [-0.003, +0.038] | -0.002 | -0.042 |
| synthetic_capacity_clusters | covariate_shift | forest_depth_1 | 0.717 | 537 | yes | 0.302 | +0.048 [+0.021, +0.075] | -0.032 | -0.107 |
| synthetic_capacity_clusters | measurement_noise | forest_depth_1 | 0.709 | 233 | yes | 0.305 | +0.034 [+0.013, +0.054] | -0.001 | -0.066 |
| synthetic_capacity_clusters | in_distribution | forest_depth_2 | 0.756 | 195 | yes | 0.323 | +0.002 [-0.013, +0.017] | -0.018 | -0.037 |
| synthetic_capacity_clusters | covariate_shift | forest_depth_2 | 0.747 | 469 | yes | 0.351 | +0.030 [+0.018, +0.042] | -0.069 | -0.164 |
| synthetic_capacity_clusters | measurement_noise | forest_depth_2 | 0.728 | 218 | yes | 0.337 | -0.005 [-0.017, +0.007] | -0.036 | -0.091 |
| synthetic_capacity_clusters | in_distribution | forest_depth_4 | 0.786 | 171 | yes | 0.402 | -0.005 [-0.016, +0.006] | -0.080 | -0.052 |
| synthetic_capacity_clusters | covariate_shift | forest_depth_4 | 0.791 | 375 | yes | 0.391 | +0.012 [-0.004, +0.028] | -0.128 | -0.208 |
| synthetic_capacity_clusters | measurement_noise | forest_depth_4 | 0.756 | 195 | yes | 0.383 | -0.007 [-0.020, +0.006] | -0.073 | -0.110 |
| synthetic_capacity_clusters | in_distribution | forest_depth_8 | 0.831 | 136 | yes | 0.495 | -0.003 [-0.011, +0.005] | -0.169 | -0.083 |
| synthetic_capacity_clusters | covariate_shift | forest_depth_8 | 0.822 | 319 | yes | 0.455 | +0.010 [-0.001, +0.022] | -0.214 | -0.261 |
| synthetic_capacity_clusters | measurement_noise | forest_depth_8 | 0.785 | 172 | yes | 0.408 | +0.002 [-0.011, +0.016] | -0.131 | -0.135 |
| synthetic_capacity_clusters | in_distribution | forest_depth_full | 0.838 | 130 | yes | 0.528 | +0.000 [-0.014, +0.015] | -0.206 | -0.089 |
| synthetic_capacity_clusters | covariate_shift | forest_depth_full | 0.828 | 309 | yes | 0.468 | +0.010 [-0.005, +0.024] | -0.235 | -0.279 |
| synthetic_capacity_clusters | measurement_noise | forest_depth_full | 0.788 | 170 | yes | 0.412 | +0.006 [-0.009, +0.020] | -0.135 | -0.130 |
| synthetic_capacity_clusters | in_distribution | logistic | 0.747 | 202 | yes | 0.357 | +0.078 [+0.054, +0.102] | +0.030 | -0.035 |
| synthetic_capacity_clusters | covariate_shift | logistic | 0.741 | 478 | yes | 0.367 | +0.101 [+0.082, +0.119] | +0.044 | -0.176 |
| synthetic_capacity_clusters | measurement_noise | logistic | 0.737 | 210 | yes | 0.314 | +0.053 [+0.021, +0.086] | +0.038 | -0.061 |
| synthetic_capacity_imbalanced | in_distribution | forest_depth_1 | 0.636 | 178 | yes | 0.415 | +0.060 [+0.043, +0.077] | +0.018 | -0.027 |
| synthetic_capacity_imbalanced | covariate_shift | forest_depth_1 | 0.667 | 691 | yes | 0.283 | +0.042 [+0.016, +0.068] | +0.057 | -0.002 |
| synthetic_capacity_imbalanced | measurement_noise | forest_depth_1 | 0.630 | 182 | yes | 0.395 | +0.049 [+0.031, +0.068] | +0.006 | -0.078 |
| synthetic_capacity_imbalanced | in_distribution | forest_depth_2 | 0.710 | 136 | yes | 0.412 | +0.014 [-0.008, +0.036] | -0.004 | -0.022 |
| synthetic_capacity_imbalanced | covariate_shift | forest_depth_2 | 0.686 | 655 | yes | 0.307 | +0.042 [+0.014, +0.069] | +0.079 | +0.032 |
| synthetic_capacity_imbalanced | measurement_noise | forest_depth_2 | 0.690 | 154 | yes | 0.411 | +0.015 [-0.019, +0.049] | -0.013 | -0.089 |
| synthetic_capacity_imbalanced | in_distribution | forest_depth_4 | 0.780 | 107 | yes | 0.488 | -0.026 [-0.051, +0.000] | -0.103 | -0.025 |
| synthetic_capacity_imbalanced | covariate_shift | forest_depth_4 | 0.728 | 571 | yes | 0.375 | -0.002 [-0.028, +0.023] | +0.073 | -0.008 |
| synthetic_capacity_imbalanced | measurement_noise | forest_depth_4 | 0.751 | 135 | yes | 0.471 | -0.026 [-0.050, -0.002] | -0.098 | -0.134 |
| synthetic_capacity_imbalanced | in_distribution | forest_depth_8 | 0.820 | 87 | yes | 0.517 | -0.019 [-0.057, +0.019] | -0.157 | -0.049 |
| synthetic_capacity_imbalanced | covariate_shift | forest_depth_8 | 0.771 | 472 | yes | 0.427 | -0.045 [-0.071, -0.019] | +0.019 | -0.048 |
| synthetic_capacity_imbalanced | measurement_noise | forest_depth_8 | 0.782 | 124 | yes | 0.475 | -0.019 [-0.049, +0.010] | -0.118 | -0.132 |
| synthetic_capacity_imbalanced | in_distribution | forest_depth_full | 0.824 | 86 | yes | 0.529 | -0.024 [-0.052, +0.005] | -0.181 | -0.050 |
| synthetic_capacity_imbalanced | covariate_shift | forest_depth_full | 0.784 | 436 | yes | 0.445 | -0.038 [-0.060, -0.016] | -0.019 | -0.072 |
| synthetic_capacity_imbalanced | measurement_noise | forest_depth_full | 0.788 | 122 | yes | 0.478 | -0.020 [-0.042, +0.001] | -0.126 | -0.137 |
| synthetic_capacity_imbalanced | in_distribution | logistic | 0.702 | 145 | yes | 0.451 | +0.047 [+0.016, +0.078] | +0.003 | -0.029 |
| synthetic_capacity_imbalanced | covariate_shift | logistic | 0.713 | 520 | yes | 0.353 | +0.040 [-0.005, +0.085] | +0.024 | -0.044 |
| synthetic_capacity_imbalanced | measurement_noise | logistic | 0.694 | 158 | yes | 0.402 | +0.062 [+0.042, +0.082] | +0.021 | -0.076 |
| digits_odd_vs_even | in_distribution | forest_depth_1 | 0.842 | 57 | yes | 0.513 | +0.121 [+0.070, +0.171] | -0.019 | -0.047 |
| digits_odd_vs_even | covariate_shift | forest_depth_1 | 0.750 | 213 | yes | 0.367 | +0.136 [+0.104, +0.168] | +0.147 | +0.033 |
| digits_odd_vs_even | measurement_noise | forest_depth_1 | 0.822 | 64 | yes | 0.443 | +0.075 [+0.027, +0.123] | +0.008 | -0.085 |
| digits_odd_vs_even | in_distribution | forest_depth_2 | 0.874 | 45 | yes | 0.608 | +0.150 [+0.094, +0.206] | -0.077 | -0.080 |
| digits_odd_vs_even | covariate_shift | forest_depth_2 | 0.764 | 200 | yes | 0.393 | +0.122 [+0.097, +0.148] | +0.152 | +0.033 |
| digits_odd_vs_even | measurement_noise | forest_depth_2 | 0.853 | 53 | yes | 0.519 | +0.059 [+0.023, +0.095] | -0.033 | -0.127 |
| digits_odd_vs_even | in_distribution | forest_depth_4 | 0.932 | 24 | yes | 0.799 | +0.087 [+0.058, +0.116] | -0.210 | -0.089 |
| digits_odd_vs_even | covariate_shift | forest_depth_4 | 0.810 | 160 | yes | 0.515 | +0.055 [+0.006, +0.104] | +0.117 | -0.029 |
| digits_odd_vs_even | measurement_noise | forest_depth_4 | 0.902 | 36 | yes | 0.645 | +0.060 [-0.004, +0.123] | -0.150 | -0.167 |
| digits_odd_vs_even | in_distribution | forest_depth_8 | 0.966 | 12 | no | 0.976 | -0.049 [-0.089, -0.009] | -0.272 | -0.031 |
| digits_odd_vs_even | covariate_shift | forest_depth_8 | 0.838 | 136 | yes | 0.726 | -0.076 [-0.127, -0.025] | -0.021 | -0.200 |
| digits_odd_vs_even | measurement_noise | forest_depth_8 | 0.931 | 25 | yes | 0.757 | -0.048 [-0.096, +0.000] | -0.276 | -0.195 |
| digits_odd_vs_even | in_distribution | forest_depth_full | 0.968 | 12 | no | 0.977 | -0.089 [-0.143, -0.034] | -0.276 | -0.041 |
| digits_odd_vs_even | covariate_shift | forest_depth_full | 0.839 | 136 | yes | 0.726 | -0.070 [-0.124, -0.016] | -0.017 | -0.200 |
| digits_odd_vs_even | measurement_noise | forest_depth_full | 0.932 | 24 | yes | 0.763 | -0.052 [-0.120, +0.017] | -0.270 | -0.201 |
| digits_odd_vs_even | in_distribution | logistic | 0.914 | 31 | yes | 0.690 | +0.234 [+0.213, +0.255] | +0.053 | -0.081 |
| digits_odd_vs_even | covariate_shift | logistic | 0.780 | 186 | yes | 0.411 | +0.166 [+0.131, +0.201] | +0.184 | +0.066 |
| digits_odd_vs_even | measurement_noise | logistic | 0.865 | 49 | yes | 0.552 | +0.224 [+0.174, +0.273] | +0.069 | -0.137 |

## C1 groups

| Dataset | Condition | Spearman ρ |
|---|---|---:|
| digits_odd_vs_even | in_distribution | -0.500 |
| digits_odd_vs_even | covariate_shift | -0.900 |
| digits_odd_vs_even | measurement_noise | -0.900 |
| synthetic_capacity_clusters | in_distribution | -0.600 |
| synthetic_capacity_clusters | covariate_shift | -1.000 |
| synthetic_capacity_clusters | measurement_noise | -0.100 |
| synthetic_capacity_imbalanced | in_distribution | -0.700 |
| synthetic_capacity_imbalanced | covariate_shift | -0.800 |
| synthetic_capacity_imbalanced | measurement_noise | -0.700 |

## Interpretation (written after the run)

Three of four preregistered hypotheses were confirmed. Within one model family, the benefit of combining margin, OOD and disagreement signals falls steadily as capacity rises (C1: negative trend in all 9 dataset-condition groups). At depth 1 the learned router beat confidence in 8 of 9 cells (C3). At unlimited depth it never did (C4), and in 2 of 8 cells it was clearly worse, so extra signals can actively hurt a strong model's routing.

C2, which used the primary model's balanced accuracy as the measure of fit, was not confirmed (Spearman ρ = −0.11, p = 0.22). An exploratory check, done after the run, suggests why. Accuracy mixes how hard the task is with how well the model fits it. Within each dataset the association was negative for both synthetic tasks (ρ = −0.48 and −0.80) but not for digits (ρ = −0.12). On digits, logistic regression is accurate (0.91 balanced accuracy) yet still gains the most from extra signals. Raw accuracy is therefore not the right measure; what matters appears to be structural capacity relative to the task.

The practical conclusion is a capacity-dependent routing policy: rank by calibrated confidence for flexible models, and add a learned combination of reliability signals for constrained or interpretable models. This should be validated on real credit data before any change to the locked governance rules.


## Deviations from the preregistration

- None.
