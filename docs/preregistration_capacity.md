# Preregistration: does the value of extra reliability signals fall as model capacity rises?

**Registered:** 2026-12-14, before any capacity-study data were run. This file
and `src/trustlens/capacity_study.py` are committed before
`results/capacity_study.json` exists.

## Motivation

The v0.6.0 confirmation study found that a router learned from margin, OOD and
disagreement signals beat confidence-only review for logistic regression but
not for random forests or gradient boosting. That interpretation was formed
after the run. This study tests it directly by varying the capacity of one
model family while holding everything else fixed.

## Capacity ladder

The primary model is a sigmoid-calibrated random forest (200 trees, minimum 3
samples per leaf) with `max_depth` of **1, 2, 4, 8 and unlimited**, in that
order of increasing capacity. Logistic regression is also run as an off-ladder
reference and is excluded from C1, C3 and C4. The disagreement signal always
uses the same three unrestricted model families.

## Data

| Name | Source | Records | Status |
|---|---|---:|---|
| `synthetic_capacity_clusters` | `make_classification(n_samples=4000, n_features=12, n_informative=6, n_redundant=2, n_clusters_per_class=3, flip_y=0.03, class_sep=0.6, random_state=2031)` | 4,000 | unseen |
| `synthetic_capacity_imbalanced` | `make_classification(n_samples=4000, n_features=18, n_informative=7, n_redundant=4, weights=[0.75], flip_y=0.04, class_sep=0.7, random_state=2032)` | 4,000 | unseen |
| `digits_odd_vs_even` | scikit-learn digits, odd vs even | 1,797 | reused from v0.6.0 as a replication dataset |

## Procedure

The three v0.5 conditions (in-distribution, covariate shift, measurement noise),
10 repeats with seeds 600–609, threshold 0.5 and a 20% review budget. For every
cell (dataset × condition × model), **gain** is the mean over repeats of
learned-router error capture minus confidence-only error capture, with a 95%
t-interval across repeats. A cell is eligible if the model makes at least 20
test errors per repeat on average.

## Hypotheses and decision rules

| ID | Hypothesis | Confirmed if |
|---|---|---|
| C1 | Gain falls as forest depth rises | In each dataset × condition group with at least three eligible ladder cells, compute Spearman's ρ between depth rank and gain. ρ < 0 in at least 80% of those groups (one-sided sign test p < 0.05 when there are 9 groups) |
| C2 | Gain is larger when the primary model fits worse | Across all eligible cells, including logistic regression, Spearman's ρ between the primary model's test balanced accuracy and gain is negative, with a one-sided permutation p < 0.05 (10,000 permutations) |
| C3 | At depth 1, the learned router beats confidence | The gain interval lies above 0 in more than half of the eligible depth-1 cells |
| C4 | At unlimited depth, the learned router does not beat confidence | The gain interval lies above 0 in at most one eligible unlimited-depth cell |

## Reporting commitments

All cells and all four verdicts are reported whatever the outcome. The
equal-weight composite and the OOD-first gate are reported descriptively. No
dataset, model, condition or rule is changed after the run; any deviation is
listed in the report. Results are retrospective routing evidence and say
nothing about human reviewers.
