# Governance Routing vs Confidence-Only Review

**Research question.** Does combining uncertainty, out-of-distribution and model-disagreement signals route erroneous predictions to human review more effectively than confidence scores alone?

**Scope.** Retrospective routing evaluation under declared conditions; assumes a reviewer would recognise every routed error. Not evidence of human reviewer performance or suitability for real decisions.

## Design

- Primary model: sigmoid-calibrated random forest, as in the governed credit model.
- Signals: distance from the decision threshold (margin), Isolation Forest out-of-distribution score, and the standard deviation of logistic-regression, random-forest and gradient-boosting probabilities (disagreement).
- Each signal is converted to a percentile against a calibration split that is never used for fitting or testing; composites use fixed equal weights declared before results were inspected.
- Review budgets: 10%, 20%, 30%; primary budget 20%.
- 10 repeated splits per dataset and condition; 1000 paired bootstrap resamples over test records for 95% intervals.
- Conditions: in-distribution split; covariate shift (train on the lower 75% of the first principal component, test on a half-shifted mix); measurement noise (Gaussian noise of 0.5 training SD on test features).

## Errors sent to review at a 20% budget

Share of all model errors that the routing score sends to human review (higher is better). Random review would capture about 20%.

| Dataset | Condition | Error rate | Random | Confidence only | Margin + OOD | Margin + disagreement | Governance composite | Oracle |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic_credit_like | in_distribution | 0.148 | 0.196 | 0.498 | 0.315 | 0.425 | 0.306 | 1.000 |
| synthetic_credit_like | covariate_shift | 0.199 | 0.190 | 0.428 | 0.391 | 0.393 | 0.360 | 0.981 |
| synthetic_credit_like | measurement_noise | 0.193 | 0.208 | 0.381 | 0.296 | 0.345 | 0.291 | 0.981 |
| synthetic_multimodal | in_distribution | 0.194 | 0.197 | 0.419 | 0.304 | 0.322 | 0.266 | 0.985 |
| synthetic_multimodal | covariate_shift | 0.254 | 0.206 | 0.345 | 0.348 | 0.306 | 0.341 | 0.789 |
| synthetic_multimodal | measurement_noise | 0.266 | 0.200 | 0.347 | 0.277 | 0.286 | 0.261 | 0.753 |
| wisconsin_breast_cancer | in_distribution | 0.053 | 0.248 | 0.847 | 0.511 | 0.864 | 0.777 | 1.000 |
| wisconsin_breast_cancer | covariate_shift | 0.042 | 0.161 | 0.891 | 0.443 | 0.883 | 0.638 | 1.000 |
| wisconsin_breast_cancer | measurement_noise | 0.061 | 0.163 | 0.740 | 0.491 | 0.783 | 0.617 | 1.000 |

## Paired comparison with confidence-only review

Difference in error capture at 20% (positive favours the challenger) and in AURC (negative favours the challenger), with 95% paired bootstrap intervals.

| Dataset | Condition | Challenger | Capture Δ | 95% CI | AURC Δ | 95% CI | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| synthetic_credit_like | in_distribution | governance_composite | -0.192 | [-0.225, -0.162] | +0.0388 | [+0.0337, +0.0444] | worse |
| synthetic_credit_like | in_distribution | margin_plus_disagreement | -0.073 | [-0.108, -0.050] | +0.0157 | [+0.0124, +0.0190] | worse |
| synthetic_credit_like | in_distribution | margin_plus_ood | -0.183 | [-0.215, -0.150] | +0.0392 | [+0.0340, +0.0446] | worse |
| synthetic_credit_like | covariate_shift | governance_composite | -0.068 | [-0.088, -0.054] | +0.0301 | [+0.0272, +0.0331] | worse |
| synthetic_credit_like | covariate_shift | margin_plus_disagreement | -0.035 | [-0.053, -0.022] | +0.0149 | [+0.0127, +0.0168] | worse |
| synthetic_credit_like | covariate_shift | margin_plus_ood | -0.037 | [-0.056, -0.025] | +0.0322 | [+0.0291, +0.0355] | worse |
| synthetic_credit_like | measurement_noise | governance_composite | -0.090 | [-0.123, -0.069] | +0.0335 | [+0.0277, +0.0402] | worse |
| synthetic_credit_like | measurement_noise | margin_plus_disagreement | -0.037 | [-0.066, -0.015] | +0.0129 | [+0.0088, +0.0172] | worse |
| synthetic_credit_like | measurement_noise | margin_plus_ood | -0.086 | [-0.117, -0.062] | +0.0378 | [+0.0323, +0.0442] | worse |
| synthetic_multimodal | in_distribution | governance_composite | -0.153 | [-0.184, -0.127] | +0.0658 | [+0.0572, +0.0738] | worse |
| synthetic_multimodal | in_distribution | margin_plus_disagreement | -0.098 | [-0.130, -0.077] | +0.0321 | [+0.0275, +0.0366] | worse |
| synthetic_multimodal | in_distribution | margin_plus_ood | -0.116 | [-0.147, -0.088] | +0.0417 | [+0.0352, +0.0477] | worse |
| synthetic_multimodal | covariate_shift | governance_composite | -0.003 | [-0.018, +0.013] | +0.0403 | [+0.0349, +0.0454] | no clear difference |
| synthetic_multimodal | covariate_shift | margin_plus_disagreement | -0.039 | [-0.053, -0.026] | +0.0216 | [+0.0181, +0.0248] | worse |
| synthetic_multimodal | covariate_shift | margin_plus_ood | +0.004 | [-0.010, +0.017] | +0.0304 | [+0.0257, +0.0348] | no clear difference |
| synthetic_multimodal | measurement_noise | governance_composite | -0.086 | [-0.111, -0.065] | +0.0569 | [+0.0479, +0.0656] | worse |
| synthetic_multimodal | measurement_noise | margin_plus_disagreement | -0.061 | [-0.080, -0.038] | +0.0221 | [+0.0170, +0.0271] | worse |
| synthetic_multimodal | measurement_noise | margin_plus_ood | -0.070 | [-0.090, -0.050] | +0.0628 | [+0.0545, +0.0714] | worse |
| wisconsin_breast_cancer | in_distribution | governance_composite | -0.070 | [-0.182, +0.008] | +0.0019 | [+0.0003, +0.0035] | no clear difference |
| wisconsin_breast_cancer | in_distribution | margin_plus_disagreement | +0.017 | [-0.029, +0.078] | -0.0011 | [-0.0020, -0.0004] | no clear difference |
| wisconsin_breast_cancer | in_distribution | margin_plus_ood | -0.336 | [-0.474, -0.184] | +0.0087 | [+0.0048, +0.0135] | worse |
| wisconsin_breast_cancer | covariate_shift | governance_composite | -0.253 | [-0.347, -0.166] | +0.0055 | [+0.0033, +0.0076] | worse |
| wisconsin_breast_cancer | covariate_shift | margin_plus_disagreement | -0.008 | [-0.043, +0.027] | -0.0016 | [-0.0033, -0.0006] | no clear difference |
| wisconsin_breast_cancer | covariate_shift | margin_plus_ood | -0.448 | [-0.542, -0.347] | +0.0163 | [+0.0122, +0.0206] | worse |
| wisconsin_breast_cancer | measurement_noise | governance_composite | -0.123 | [-0.282, +0.043] | +0.0054 | [+0.0018, +0.0098] | no clear difference |
| wisconsin_breast_cancer | measurement_noise | margin_plus_disagreement | +0.043 | [-0.056, +0.126] | -0.0002 | [-0.0015, +0.0011] | no clear difference |
| wisconsin_breast_cancer | measurement_noise | margin_plus_ood | -0.249 | [-0.439, -0.092] | +0.0144 | [+0.0079, +0.0222] | worse |

## Summary

Across 9 dataset-condition cells, the governance composite captured clearly more errors than confidence-only review in 0, clearly fewer in 6, and showed no clear difference in 3 (95% interval of the paired difference excluding or including zero).

## Interpretation

The hypothesis that blending reliability signals into one routing score beats confidence alone is **not supported**. Out-of-distribution and disagreement scores measure how *unusual* a record is, not how likely the model is to be *wrong*; averaging their percentiles with the threshold margin dilutes the strongest error signal. Under covariate shift the gap narrows, which is where unusualness and error begin to coincide.

The design implication for TrustLens is that signals should keep separate roles. Calibrated confidence should rank individual records for review, while drift and out-of-distribution checks act as system-level gates that pause or escalate processing. The locked rules in `trustlens.governance` already follow that gate structure; this experiment provides evidence for keeping it rather than replacing it with a blended score. Whether gates improve *human* decisions remains the question for the preregistered pilot.

## Limitations

- Error capture assumes a reviewer recognises every routed error; the preregistered human-factors pilot is needed to test that assumption.
- Synthetic datasets control difficulty and shift but do not represent real applicants. The South German Credit run is reproducible with `trustlens-routing-experiment --include-credit` and requires network access to the UCI archive.
- Repeats share one dataset per cell, so intervals describe sampling variability of the test records, not of the data-generating population.
- Equal composite weights are a declared default, not an optimised policy; learned weights would need a separate validation split.
