# Preregistration: generalisation of capacity-dependent routing

**Registered:** 2026-12-14, before any generalisation-study data were run. This
file and `src/trustlens/generalisation_study.py` are committed before
`results/generalisation_study.json` or any credit-domain result exists.

## Motivation

The v0.7.0 capacity study showed, for random forests, that combining margin,
OOD and disagreement signals helps constrained models route errors and does not
help flexible ones. Three questions remain:

1. Does the pattern hold for a **second model family**?
2. Is there a **better measure of fit** than balanced accuracy, which failed?
3. Can a routing **policy** that chooses between confidence and the learned
   router, using only calibration data, capture the benefit without harm?

A fourth part tests the pattern on **real credit data**. That part needs network
access, so it runs in continuous integration; its hypothesis is fixed here.

## Models

- **Boosting capacity ladder** (uncalibrated histogram gradient boosting,
  learning rate 0.1), rung → (max depth, iterations): 1 → (1, 10),
  2 → (2, 30), 3 → (3, 60), 4 → (6, 150), 5 → (unlimited, 300).
- **References:** logistic regression and the unlimited-depth calibrated
  forest. They are excluded from G1 and included in G2–G4.

## New measures

- **Misfit gap:** on the calibration split, the primary model's Brier score
  minus the lowest Brier score among the three fixed disagreement models
  (logistic regression, random forest, gradient boosting). A positive value
  means a better-fitting model of a standard family exists for this task. It
  uses no test data.
- **Adaptive router:** the calibration split is halved. On each half, a learned
  router fitted on the other half is compared with confidence ranking by error
  capture at a 20% budget. If the learned router's mean capture is higher, the
  learned router (refitted on the full calibration split) is used on the test
  split; otherwise confidence ranking is used.

## Offline data (none used before)

| Name | Source | Records |
|---|---|---:|
| `synthetic_general_a` | `make_classification(n_samples=4000, n_features=14, n_informative=6, n_redundant=3, n_clusters_per_class=3, flip_y=0.03, class_sep=0.6, random_state=2041)` | 4,000 |
| `synthetic_general_b` | `make_classification(n_samples=4000, n_features=20, n_informative=8, n_redundant=4, weights=[0.7], flip_y=0.04, class_sep=0.7, random_state=2042)` | 4,000 |
| `digits_low_vs_high` | scikit-learn digits, target = digit ≥ 5 (a new task on reused images) | 1,797 |

## Procedure

The three standard conditions, 8 repeats with seeds 700–707, threshold 0.5 and
a 20% review budget. **Gain** is router capture minus confidence capture,
averaged over repeats, with a 95% t-interval across repeats. A cell is
eligible if the model makes at least 20 test errors per repeat on average.

## Hypotheses and decision rules (offline)

| ID | Hypothesis | Confirmed if |
|---|---|---|
| G1 | Learned-router gain falls as boosting capacity rises | In each dataset × condition group with at least three eligible ladder cells, Spearman's ρ between rung and gain is below 0 in at least 80% of groups, with a one-sided sign-test p < 0.05 |
| G2 | Misfit gap predicts learned-router gain | Across all eligible cells, Spearman's ρ between mean misfit gap and gain is above 0 with a one-sided permutation p < 0.05 (10,000 permutations), **and** ρ > 0 within at least 2 of the 3 datasets |
| G3 | The adaptive router is safe | Clearly worse than confidence (interval below 0) in at most 10% of eligible cells |
| G4 | The adaptive router helps | Clearly better than confidence (interval above 0) in at least 25% of eligible cells |

## Credit-domain hypothesis (runs in CI)

Data: FICO HELOC cleaned (OpenML 45554, CC0), with missing values replaced by
column medians computed on the full dataset before splitting. Primary models:
calibrated forest at depth 1 and unlimited, and logistic regression.
Conditions: in-distribution and covariate shift. Five repeats with seeds
700–704.

| ID | Hypothesis | Confirmed if |
|---|---|---|
| G5 | On real credit data, extra signals help the depth-1 forest more than the unlimited forest | In both conditions, mean gain at depth 1 exceeds mean gain at unlimited depth, and the adaptive router is not clearly worse than confidence in any credit cell |

## Reporting commitments

All cells and verdicts are reported whatever the outcome. Nothing is added or
removed after the run; deviations are listed in the report. Results are
retrospective routing evidence and say nothing about human reviewers.
