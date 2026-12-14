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

Difference in error capture at 20% (positive favours the challenger) and in AURC (negative favours the challenger), with 95% paired bootstrap intervals over test records. The repeat-level interval treats each of the repeated splits as one observation, which is wider and less optimistic. Verdicts use the bootstrap interval as declared.

| Dataset | Condition | Challenger | Capture Δ | 95% CI | Repeat-level 95% CI | AURC Δ | 95% CI | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| synthetic_credit_like | in_distribution | governance_composite | -0.192 | [-0.225, -0.162] | [-0.210, -0.175] | +0.0388 | [+0.0337, +0.0444] | worse |
| synthetic_credit_like | in_distribution | margin_plus_disagreement | -0.073 | [-0.108, -0.050] | [-0.090, -0.057] | +0.0157 | [+0.0124, +0.0190] | worse |
| synthetic_credit_like | in_distribution | margin_plus_ood | -0.183 | [-0.215, -0.150] | [-0.209, -0.157] | +0.0392 | [+0.0340, +0.0446] | worse |
| synthetic_credit_like | covariate_shift | governance_composite | -0.068 | [-0.088, -0.054] | [-0.085, -0.052] | +0.0301 | [+0.0272, +0.0331] | worse |
| synthetic_credit_like | covariate_shift | margin_plus_disagreement | -0.035 | [-0.053, -0.022] | [-0.055, -0.014] | +0.0149 | [+0.0127, +0.0168] | worse |
| synthetic_credit_like | covariate_shift | margin_plus_ood | -0.037 | [-0.056, -0.025] | [-0.059, -0.014] | +0.0322 | [+0.0291, +0.0355] | worse |
| synthetic_credit_like | measurement_noise | governance_composite | -0.090 | [-0.123, -0.069] | [-0.136, -0.045] | +0.0335 | [+0.0277, +0.0402] | worse |
| synthetic_credit_like | measurement_noise | margin_plus_disagreement | -0.037 | [-0.066, -0.015] | [-0.067, -0.006] | +0.0129 | [+0.0088, +0.0172] | worse |
| synthetic_credit_like | measurement_noise | margin_plus_ood | -0.086 | [-0.117, -0.062] | [-0.121, -0.050] | +0.0378 | [+0.0323, +0.0442] | worse |
| synthetic_multimodal | in_distribution | governance_composite | -0.153 | [-0.184, -0.127] | [-0.173, -0.134] | +0.0658 | [+0.0572, +0.0738] | worse |
| synthetic_multimodal | in_distribution | margin_plus_disagreement | -0.098 | [-0.130, -0.077] | [-0.123, -0.073] | +0.0321 | [+0.0275, +0.0366] | worse |
| synthetic_multimodal | in_distribution | margin_plus_ood | -0.116 | [-0.147, -0.088] | [-0.131, -0.101] | +0.0417 | [+0.0352, +0.0477] | worse |
| synthetic_multimodal | covariate_shift | governance_composite | -0.003 | [-0.018, +0.013] | [-0.025, +0.018] | +0.0403 | [+0.0349, +0.0454] | no clear difference |
| synthetic_multimodal | covariate_shift | margin_plus_disagreement | -0.039 | [-0.053, -0.026] | [-0.059, -0.018] | +0.0216 | [+0.0181, +0.0248] | worse |
| synthetic_multimodal | covariate_shift | margin_plus_ood | +0.004 | [-0.010, +0.017] | [-0.008, +0.015] | +0.0304 | [+0.0257, +0.0348] | no clear difference |
| synthetic_multimodal | measurement_noise | governance_composite | -0.086 | [-0.111, -0.065] | [-0.113, -0.060] | +0.0569 | [+0.0479, +0.0656] | worse |
| synthetic_multimodal | measurement_noise | margin_plus_disagreement | -0.061 | [-0.080, -0.038] | [-0.092, -0.031] | +0.0221 | [+0.0170, +0.0271] | worse |
| synthetic_multimodal | measurement_noise | margin_plus_ood | -0.070 | [-0.090, -0.050] | [-0.100, -0.040] | +0.0628 | [+0.0545, +0.0714] | worse |
| wisconsin_breast_cancer | in_distribution | governance_composite | -0.070 | [-0.182, +0.008] | [-0.199, +0.060] | +0.0019 | [+0.0003, +0.0035] | no clear difference |
| wisconsin_breast_cancer | in_distribution | margin_plus_disagreement | +0.017 | [-0.029, +0.078] | [-0.021, +0.054] | -0.0011 | [-0.0020, -0.0004] | no clear difference |
| wisconsin_breast_cancer | in_distribution | margin_plus_ood | -0.336 | [-0.474, -0.184] | [-0.465, -0.207] | +0.0087 | [+0.0048, +0.0135] | worse |
| wisconsin_breast_cancer | covariate_shift | governance_composite | -0.253 | [-0.347, -0.166] | [-0.368, -0.139] | +0.0055 | [+0.0033, +0.0076] | worse |
| wisconsin_breast_cancer | covariate_shift | margin_plus_disagreement | -0.008 | [-0.043, +0.027] | [-0.025, +0.010] | -0.0016 | [-0.0033, -0.0006] | no clear difference |
| wisconsin_breast_cancer | covariate_shift | margin_plus_ood | -0.448 | [-0.542, -0.347] | [-0.590, -0.306] | +0.0163 | [+0.0122, +0.0206] | worse |
| wisconsin_breast_cancer | measurement_noise | governance_composite | -0.123 | [-0.282, +0.043] | [-0.317, +0.071] | +0.0054 | [+0.0018, +0.0098] | no clear difference |
| wisconsin_breast_cancer | measurement_noise | margin_plus_disagreement | +0.043 | [-0.056, +0.126] | [-0.028, +0.114] | -0.0002 | [-0.0015, +0.0011] | no clear difference |
| wisconsin_breast_cancer | measurement_noise | margin_plus_ood | -0.249 | [-0.439, -0.092] | [-0.386, -0.112] | +0.0144 | [+0.0079, +0.0222] | worse |

## Summary

Across 9 dataset-condition cells, the governance composite captured clearly more errors than confidence-only review in 0, clearly fewer in 6, and showed no clear difference in 3 (95% interval of the paired difference excluding or including zero).

## Interpretation

The hypothesis that blending reliability signals into one routing score beats confidence alone is **not supported**. Out-of-distribution and disagreement scores measure how *unusual* a record is, not how likely the model is to be *wrong*; averaging their percentiles with the threshold margin dilutes the strongest error signal. Under covariate shift the gap narrows, which is where unusualness and error begin to coincide.

The exploratory analyses sharpen this. A router *learned* from the calibration split was clearly better than confidence in 0 of 9 cells and clearly worse in 0: once the signals are weighted by how well they predict errors, almost all the weight returns to confidence. The OOD-first gate, which mirrors the rule order in `trustlens.governance`, was clearly worse in 7 of 9 cells, because it spends review capacity on unusual records that the model usually gets right.

**Design implication.** Calibrated confidence should decide which records use the review budget. Individual OOD flags cannot be justified as a way to find more errors. If they are kept, it should be for a different reason that needs its own evidence: for example, catching confidently wrong outputs under severe shift, or accountability for unsupported inputs. Even then they should draw on separate review capacity rather than displacing confidence-ranked cases. The locked v0.4 rules are not changed here, because changing them would require new development evidence; this is recorded as a finding for the next locked release.

Whether any routing improves *human* decisions remains the question for the preregistered pilot.

## Exploratory analyses (added after the primary result)

These routers were added *after* the primary result was known, to probe the equal-weight limitation. They are hypothesis-generating, do not change the verdicts above, and need confirmation on fresh data.

- **Learned router:** a logistic regression trained on the calibration split to predict model errors from the margin, OOD and disagreement percentiles. It never sees test labels.
- **OOD gate, then confidence:** the rule structure in `trustlens.governance`. Records above the 95th OOD percentile are reviewed first; the remaining budget is filled by confidence ranking.

| Dataset | Condition | Router | Capture at 20% | Δ vs confidence | Repeat-level 95% CI | AURC Δ |
|---|---|---|---:|---:|---:|---:|
| synthetic_credit_like | in_distribution | learned_router | 0.527 | +0.028 | [-0.009, +0.066] | -0.0043 |
| synthetic_credit_like | in_distribution | ood_gate_then_confidence | 0.450 | -0.048 | [-0.063, -0.033] | +0.0060 |
| synthetic_credit_like | covariate_shift | learned_router | 0.415 | -0.013 | [-0.039, +0.014] | -0.0006 |
| synthetic_credit_like | covariate_shift | ood_gate_then_confidence | 0.329 | -0.098 | [-0.132, -0.064] | +0.0082 |
| synthetic_credit_like | measurement_noise | learned_router | 0.383 | +0.002 | [-0.027, +0.030] | -0.0024 |
| synthetic_credit_like | measurement_noise | ood_gate_then_confidence | 0.283 | -0.099 | [-0.123, -0.074] | +0.0133 |
| synthetic_multimodal | in_distribution | learned_router | 0.419 | -0.001 | [-0.025, +0.023] | -0.0019 |
| synthetic_multimodal | in_distribution | ood_gate_then_confidence | 0.357 | -0.063 | [-0.089, -0.036] | +0.0087 |
| synthetic_multimodal | covariate_shift | learned_router | 0.344 | -0.000 | [-0.014, +0.013] | +0.0049 |
| synthetic_multimodal | covariate_shift | ood_gate_then_confidence | 0.327 | -0.017 | [-0.042, +0.008] | +0.0035 |
| synthetic_multimodal | measurement_noise | learned_router | 0.340 | -0.007 | [-0.023, +0.009] | +0.0018 |
| synthetic_multimodal | measurement_noise | ood_gate_then_confidence | 0.241 | -0.106 | [-0.130, -0.082] | +0.0230 |
| wisconsin_breast_cancer | in_distribution | learned_router | 0.861 | +0.014 | [-0.018, +0.047] | -0.0006 |
| wisconsin_breast_cancer | in_distribution | ood_gate_then_confidence | 0.792 | -0.056 | [-0.141, +0.030] | +0.0027 |
| wisconsin_breast_cancer | covariate_shift | learned_router | 0.878 | -0.013 | [-0.032, +0.007] | +0.0004 |
| wisconsin_breast_cancer | covariate_shift | ood_gate_then_confidence | 0.298 | -0.592 | [-0.734, -0.451] | +0.0185 |
| wisconsin_breast_cancer | measurement_noise | learned_router | 0.754 | +0.014 | [-0.057, +0.084] | +0.0001 |
| wisconsin_breast_cancer | measurement_noise | ood_gate_then_confidence | 0.589 | -0.152 | [-0.262, -0.041] | +0.0043 |

## Sensitivity to imperfect reviewers

Expected overall error rate after review at a 20% budget. A reviewer corrects a routed error with the given detection rate and wrongly overturns a routed correct output with the given false-overturn rate. Lower is better; the no-review column is the model's own error rate.

| Dataset | Condition | Detection | False overturn | No review | Confidence only | Governance composite | Learned router | OOD gate + confidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| synthetic_credit_like | in_distribution | 1.0 | 0.0 | 0.148 | 0.074 | 0.103 | 0.070 | 0.081 |
| synthetic_credit_like | in_distribution | 0.8 | 0.0 | 0.148 | 0.089 | 0.112 | 0.086 | 0.095 |
| synthetic_credit_like | in_distribution | 0.6 | 0.0 | 0.148 | 0.104 | 0.121 | 0.101 | 0.108 |
| synthetic_credit_like | in_distribution | 0.8 | 0.1 | 0.148 | 0.102 | 0.127 | 0.098 | 0.108 |
| synthetic_credit_like | in_distribution | 0.6 | 0.1 | 0.148 | 0.116 | 0.136 | 0.113 | 0.121 |
| synthetic_credit_like | covariate_shift | 1.0 | 0.0 | 0.199 | 0.114 | 0.127 | 0.116 | 0.133 |
| synthetic_credit_like | covariate_shift | 0.8 | 0.0 | 0.199 | 0.131 | 0.141 | 0.133 | 0.146 |
| synthetic_credit_like | covariate_shift | 0.6 | 0.0 | 0.199 | 0.148 | 0.156 | 0.149 | 0.159 |
| synthetic_credit_like | covariate_shift | 0.8 | 0.1 | 0.199 | 0.142 | 0.154 | 0.145 | 0.160 |
| synthetic_credit_like | covariate_shift | 0.6 | 0.1 | 0.199 | 0.159 | 0.169 | 0.161 | 0.173 |
| synthetic_credit_like | measurement_noise | 1.0 | 0.0 | 0.193 | 0.119 | 0.137 | 0.119 | 0.139 |
| synthetic_credit_like | measurement_noise | 0.8 | 0.0 | 0.193 | 0.134 | 0.148 | 0.134 | 0.149 |
| synthetic_credit_like | measurement_noise | 0.6 | 0.0 | 0.193 | 0.149 | 0.159 | 0.149 | 0.160 |
| synthetic_credit_like | measurement_noise | 0.8 | 0.1 | 0.193 | 0.147 | 0.162 | 0.147 | 0.164 |
| synthetic_credit_like | measurement_noise | 0.6 | 0.1 | 0.193 | 0.162 | 0.174 | 0.161 | 0.175 |
| synthetic_multimodal | in_distribution | 1.0 | 0.0 | 0.194 | 0.113 | 0.142 | 0.113 | 0.125 |
| synthetic_multimodal | in_distribution | 0.8 | 0.0 | 0.194 | 0.129 | 0.153 | 0.129 | 0.139 |
| synthetic_multimodal | in_distribution | 0.6 | 0.0 | 0.194 | 0.145 | 0.163 | 0.146 | 0.153 |
| synthetic_multimodal | in_distribution | 0.8 | 0.1 | 0.194 | 0.141 | 0.168 | 0.141 | 0.152 |
| synthetic_multimodal | in_distribution | 0.6 | 0.1 | 0.194 | 0.157 | 0.178 | 0.157 | 0.166 |
| synthetic_multimodal | covariate_shift | 1.0 | 0.0 | 0.254 | 0.167 | 0.167 | 0.167 | 0.171 |
| synthetic_multimodal | covariate_shift | 0.8 | 0.0 | 0.254 | 0.184 | 0.185 | 0.184 | 0.187 |
| synthetic_multimodal | covariate_shift | 0.6 | 0.0 | 0.254 | 0.202 | 0.202 | 0.202 | 0.204 |
| synthetic_multimodal | covariate_shift | 0.8 | 0.1 | 0.254 | 0.195 | 0.196 | 0.195 | 0.199 |
| synthetic_multimodal | covariate_shift | 0.6 | 0.1 | 0.254 | 0.213 | 0.213 | 0.213 | 0.216 |
| synthetic_multimodal | measurement_noise | 1.0 | 0.0 | 0.266 | 0.174 | 0.197 | 0.175 | 0.202 |
| synthetic_multimodal | measurement_noise | 0.8 | 0.0 | 0.266 | 0.192 | 0.211 | 0.194 | 0.215 |
| synthetic_multimodal | measurement_noise | 0.6 | 0.0 | 0.266 | 0.211 | 0.225 | 0.212 | 0.228 |
| synthetic_multimodal | measurement_noise | 0.8 | 0.1 | 0.266 | 0.203 | 0.224 | 0.205 | 0.229 |
| synthetic_multimodal | measurement_noise | 0.6 | 0.1 | 0.266 | 0.221 | 0.238 | 0.223 | 0.241 |
| wisconsin_breast_cancer | in_distribution | 1.0 | 0.0 | 0.053 | 0.007 | 0.011 | 0.006 | 0.010 |
| wisconsin_breast_cancer | in_distribution | 0.8 | 0.0 | 0.053 | 0.016 | 0.020 | 0.015 | 0.018 |
| wisconsin_breast_cancer | in_distribution | 0.6 | 0.0 | 0.053 | 0.025 | 0.028 | 0.025 | 0.027 |
| wisconsin_breast_cancer | in_distribution | 0.8 | 0.1 | 0.053 | 0.032 | 0.036 | 0.031 | 0.034 |
| wisconsin_breast_cancer | in_distribution | 0.6 | 0.1 | 0.053 | 0.041 | 0.044 | 0.040 | 0.043 |
| wisconsin_breast_cancer | covariate_shift | 1.0 | 0.0 | 0.042 | 0.004 | 0.015 | 0.005 | 0.030 |
| wisconsin_breast_cancer | covariate_shift | 0.8 | 0.0 | 0.042 | 0.012 | 0.020 | 0.012 | 0.032 |
| wisconsin_breast_cancer | covariate_shift | 0.6 | 0.0 | 0.042 | 0.019 | 0.026 | 0.020 | 0.035 |
| wisconsin_breast_cancer | covariate_shift | 0.8 | 0.1 | 0.042 | 0.028 | 0.038 | 0.029 | 0.051 |
| wisconsin_breast_cancer | covariate_shift | 0.6 | 0.1 | 0.042 | 0.036 | 0.043 | 0.036 | 0.053 |
| wisconsin_breast_cancer | measurement_noise | 1.0 | 0.0 | 0.061 | 0.016 | 0.024 | 0.015 | 0.025 |
| wisconsin_breast_cancer | measurement_noise | 0.8 | 0.0 | 0.061 | 0.025 | 0.031 | 0.024 | 0.032 |
| wisconsin_breast_cancer | measurement_noise | 0.6 | 0.0 | 0.061 | 0.034 | 0.038 | 0.033 | 0.039 |
| wisconsin_breast_cancer | measurement_noise | 0.8 | 0.1 | 0.061 | 0.040 | 0.048 | 0.040 | 0.048 |
| wisconsin_breast_cancer | measurement_noise | 0.6 | 0.1 | 0.061 | 0.049 | 0.055 | 0.049 | 0.056 |

Every router sends the same number of records to review, so the expected error rate after review is lowest for whichever router routes the most errors, at any detection or false-overturn rate. Imperfect reviewers shrink the benefit of review but cannot change the ranking of routers. Review becomes harmful when the share of routed records that are errors falls below false-overturn / (detection + false-overturn). That never happened for confidence routing here, but the margin shrinks quickly as false overturns rise.

## Regenerated-population check

Each repeat draws a fresh synthetic population, so the repeat-level interval also covers data-generation variability, not only test sampling. Values are differences in error capture at 20% versus confidence only.

| Dataset | Condition | Governance composite | 95% CI | Learned router | 95% CI | OOD gate + confidence | 95% CI |
|---|---|---:|---:|---:|---:|---:|---:|
| synthetic_credit_like | in_distribution | -0.242 | [-0.290, -0.193] | +0.003 | [-0.031, +0.037] | -0.075 | [-0.108, -0.042] |
| synthetic_credit_like | covariate_shift | -0.086 | [-0.150, -0.021] | -0.019 | [-0.044, +0.007] | -0.087 | [-0.124, -0.050] |
| synthetic_credit_like | measurement_noise | -0.153 | [-0.194, -0.111] | -0.002 | [-0.031, +0.027] | -0.178 | [-0.219, -0.138] |
| synthetic_multimodal | in_distribution | -0.225 | [-0.266, -0.184] | -0.000 | [-0.024, +0.023] | -0.062 | [-0.087, -0.037] |
| synthetic_multimodal | covariate_shift | -0.067 | [-0.109, -0.025] | -0.010 | [-0.031, +0.010] | -0.093 | [-0.147, -0.040] |
| synthetic_multimodal | measurement_noise | -0.107 | [-0.133, -0.081] | -0.007 | [-0.022, +0.007] | -0.111 | [-0.133, -0.088] |

## Limitations and how they were addressed

| Limitation | Status | What was done |
|---|---|---|
| Error capture assumes a perfect reviewer | Partly addressed | Imperfect-reviewer sensitivity analysis above. Real reviewer behaviour still needs the preregistered human-factors pilot. |
| Intervals covered test-record sampling only | Addressed | Repeat-level intervals for every comparison and a regenerated-population check for the synthetic datasets. |
| Equal composite weights are not optimised | Addressed (exploratory) | Learned router fitted on the calibration split, and the OOD-gate rule used by the governance engine. |
| Mostly synthetic data; no credit-domain routing evidence | Open until the CI run completes | CI runs `trustlens-routing-experiment --include-credit` and uploads the result as a build artifact; locally, `--credit-cache` accepts a downloaded, checksum-verified archive. |
| Exploratory routers were added after seeing results | Open | Clearly labelled; they must be confirmed on a dataset not used here before any claim is made. |
| One primary model family (calibrated random forest) | Open | Results may differ for models with poorer calibration, where confidence is a weaker error signal. |
| Few errors on the breast-cancer data | Open | Intervals there are wide; conclusions rest mainly on the synthetic tasks. |
