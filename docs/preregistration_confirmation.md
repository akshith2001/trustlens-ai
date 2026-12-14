# Preregistration: confirmation of the routing findings

**Registered:** 2026-12-14, before any confirmation data were run. This file and
`src/trustlens/confirmation_study.py` are committed to version control before the
results file `results/confirmation_study.json` exists, so the commit history
shows that the hypotheses, datasets, models and decision rules came first.

## Why a confirmation study

The v0.5.1 routing experiment reported two exploratory findings that were added
after its primary result was known:

1. a router learned from the calibration split matched confidence-only review
   but was never clearly better; and
2. an OOD-first gate, mirroring `trustlens.governance`, routed clearly fewer
   errors in 7 of 9 cells.

Exploratory findings need to be tested on data that did not shape them. This
study also tests whether the primary finding depends on the calibrated random
forest.

## Data (none used in v0.5.x)

| Name | Source | Records |
|---|---|---:|
| `synthetic_confirm_imbalanced` | `make_classification(n_samples=4000, n_features=16, n_informative=6, n_redundant=3, weights=[0.8], flip_y=0.04, class_sep=0.7, random_state=2027)` | 4,000 |
| `synthetic_confirm_nonlinear` | `make_classification(n_samples=4000, n_features=10, n_informative=5, n_redundant=2, n_clusters_per_class=4, flip_y=0.02, class_sep=0.5, random_state=2028)` | 4,000 |
| `digits_odd_vs_even` | scikit-learn handwritten digits, target = digit is odd | 1,797 |

## Primary models

`calibrated_forest` (as before), `logistic` (standardised logistic
regression) and `uncalibrated_boosting` (histogram gradient boosting without
post-hoc calibration). The disagreement signal always uses the same three model
families.

## Conditions, splits and repeats

The three v0.5 conditions (in-distribution, covariate shift, measurement noise),
the same split procedure and 10 repeats with seeds 542–551 (new seeds). Decision
threshold 0.5.

## Routers and outcome

Routers: `confidence_only`, `governance_composite` (equal weights),
`learned_router` and `ood_gate_then_confidence`, all defined exactly as in
v0.5.1. The outcome is error capture at a 20% review budget. For each cell
(dataset × condition × model) the statistic is the mean over repeats of
*router capture − confidence capture*, with a two-sided 95% t-interval across
the 10 repeats.

A cell is **eligible** if the model makes at least 20 test errors per repeat on
average; ineligible cells are reported but excluded from the verdicts.

## Hypotheses and decision rules

A cell is *worse* if the interval's upper bound is below 0, *better* if its
lower bound is above 0, otherwise *no clear difference*.

| ID | Hypothesis | Confirmed if |
|---|---|---|
| H1 | The equal-weight composite routes fewer errors than confidence | worse in more than half of eligible cells and better in none |
| H2 | The OOD-first gate routes fewer errors than confidence | worse in more than half of eligible cells and better in none |
| H3 | The learned router is not clearly better than confidence | better in at most 10% of eligible cells |
| H4 | H1 holds for every primary model, not just the forest | H1's rule is met within each model separately |

## Reporting commitments

All cells and all four verdicts are reported whatever the outcome. No dataset,
model, condition or router is added or removed after the run. Any deviation is
listed in a "Deviations" section of the report. Results are retrospective
routing evidence only and say nothing about human reviewer performance.
