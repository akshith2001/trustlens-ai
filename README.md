# TrustLens AI

[![Tests](https://github.com/akshith2001/trustlens-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/akshith2001/trustlens-ai/actions/workflows/tests.yml)
[![CodeQL](https://github.com/akshith2001/trustlens-ai/actions/workflows/codeql.yml/badge.svg)](https://github.com/akshith2001/trustlens-ai/actions/workflows/codeql.yml)
[![Container](https://github.com/akshith2001/trustlens-ai/actions/workflows/container.yml/badge.svg)](https://github.com/akshith2001/trustlens-ai/actions/workflows/container.yml)
[![License](https://img.shields.io/github/license/akshith2001/trustlens-ai)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22664688.svg)](https://doi.org/10.5281/zenodo.22664688)

Version 0.8.1 · Python 3.11+

**Live research dashboard:**
[trustlens-governance-ai.streamlit.app](https://trustlens-governance-ai.streamlit.app/)

**Research report (updated for v0.7.0):**
[TrustLens AI: Human-Governed Machine Learning for Reliability-Aware Risk Classification](reports/TrustLens_AI_Research_Report.pdf)

**Archived preprint:**
[Zenodo DOI 10.5281/zenodo.22664688](https://doi.org/10.5281/zenodo.22664688)

**One-page research summary:**
[TrustLens AI supervisor brief](reports/TrustLens_AI_One_Page_Research_Summary.pdf)

**Headline experiment (v0.5.0):**
[Governance routing vs confidence-only review](reports/Routing_Experiment_Report.md)

**Research agenda:**
[`Evidence-Constrained Credit-Risk Decision Support Under Uncertainty`](docs/research_agenda.md)

**Human-factors pilot design:**
[`Three-arm evidence-contract study`](docs/pilot_study.md)

Related work: this project's calibration and human-review governance approach is applied to real operational data in hospitality-sustainability-ai, and to climate-scenario uncertainty in ghg-scenario-model.

TrustLens AI is a research prototype for evaluating whether machine-learning
predictions are accurate, calibrated, explainable, and suitable for human
review. The first case study uses historical credit-risk data; a later module
will evaluate computer-vision anomaly detection.

## At a glance

| Evidence | Published result |
|---|---|
| Research-question test | Blending uncertainty, OOD and disagreement caught **fewer** errors than confidence alone in 6 of 9 cells. A preregistered confirmation on unseen data showed the answer depends on the model: confidence is enough for strong models, but a learned router beat it in 7 of 9 cells for logistic regression |
| Capacity test (preregistered) | Confirmed 3 of 4 hypotheses: the benefit of extra signals falls as model capacity rises. A learned router beat confidence in 8 of 9 cells for depth-1 forests and in none for unrestricted forests |
| Generalisation (preregistered) | Capacity effect replicated for gradient boosting; a calibration-only misfit measure predicts when extra signals help (ρ = +0.62, p = 0.0001); an adaptive router was never worse than confidence in 59 cells and kept 12 of the 13 learned-router wins |
| Most robust finding | An OOD-first review gate caught clearly fewer errors than confidence in 23 of 25 confirmation cells |
| Independent credit-domain validation | 9,871 FICO HELOC records; approximately 0.73 balanced accuracy and 0.80 ROC AUC |
| Locked historical holdout | 0.833 higher-risk recall; weighted error cost reduced from 300 to 123, with 73 false positives |
| Verification | 136 automated tests; at least 90% statement coverage enforced in CI; Tests, CodeQL and container CI |
| Governance | Authenticated API, governed thresholds, drift/OOD screening, human-review rules and chained audit records |
| Human factors | 15 synthetic vignettes, a three-arm pilot design with an answer-leak fix, an offline survey and an aggregate-only analysis tool; no participants yet |
| Reproducibility | Versioned benchmark artifacts, dataset checksums, model registry, experiment ledger, SBOM and citation metadata |
| Intended use | Educational research only; not for real lending or other high-stakes decisions |

## Governance architecture

```mermaid
flowchart LR
    A[Validated data] --> B[Locked evaluation]
    B --> C[Calibrated probability]
    C --> D{Governance engine}
    E[Population drift] --> D
    F[Individual OOD] --> D
    G[Fairness and explanations] -. audit evidence .-> D
    D -->|Supported| H[Continue and monitor]
    D -->|Uncertain or warning| I[Human review]
    D -->|OOD or material drift| J[Pause and investigate]
    H --> K[Aggregate monitoring]
    I --> L[Privacy-aware audit chain]
    J --> L
```

The predictive model does not make an autonomous decision. Reliability signals
and locked policies determine whether processing may continue, requires human
review, or must pause. See [`docs/architecture.md`](docs/architecture.md) for
the complete methodology and interpretation boundaries.

## Research question

Can a human-governed auditing layer combining cost-sensitive evaluation,
uncertainty estimation, drift detection, and explainability identify unreliable
machine-learning outputs more effectively than confidence scores alone?

### What the evidence says so far

Version 0.5.0 tests this question directly. At a fixed human-review budget,
each routing score decides which records a reviewer sees; a better score sends
more of the model's errors to review. Three datasets, three conditions
(in-distribution, covariate shift, measurement noise), ten repeated splits and
paired bootstrap intervals were declared before results were inspected.

![Errors routed to human review](figures/routing_error_capture.png)

**Result: the naive hypothesis is not supported.** Blending the threshold
margin with out-of-distribution and model-disagreement scores captured fewer
errors than confidence alone in 6 of 9 dataset-condition cells, and it never
captured clearly more. For example, it caught 31% of errors at a 20% review
budget versus 50% for confidence on the credit-like synthetic task. The
gap narrows under covariate shift, where unusual records start to be the ones
the model gets wrong.

Out-of-distribution and disagreement scores measure how *unusual* inputs are,
not how likely a single prediction is to be *wrong*. Follow-up analyses, labelled
exploratory because they were added after the primary result, point the same
way:

- **A learned router**, fitted on a calibration split to predict errors from all
  three signals, matched confidence but was never clearly better. Confidence
  already carries the usable error information.
- **An OOD-first gate**, mirroring the current rule order in
  `trustlens.governance`, caught clearly fewer errors in 7 of 9 cells. It spends
  review capacity on unusual records that the model usually gets right.
- **Imperfect reviewers**, who miss errors or overturn correct outputs, reduce
  the benefit of review but cannot change which router is best.
- **Regenerated synthetic populations** give the same conclusions with wider,
  more honest intervals.

### Preregistered confirmation (v0.6.0)

Exploratory findings need testing on data that did not shape them. The
[preregistration](docs/preregistration_confirmation.md) fixed four hypotheses,
three unseen datasets, three primary models and the decision rules. It was
committed to git *before* the run. Under those rules **no hypothesis was
confirmed as stated**, and the reason is informative:

| Primary model | Composite vs confidence | OOD gate vs confidence | Learned router vs confidence |
|---|---|---|---|
| Calibrated random forest | worse in 7 of 8 | worse in 8 of 8 | never better |
| Gradient boosting | worse in 8 of 8 | worse in 8 of 8 | never better |
| Logistic regression | never worse | worse in 7 of 9 | **better in 7 of 9** (up to +24 points) |

Confidence is the best routing signal when the model fits the data well. When
the model is constrained or misspecified, its confidence is a weaker error
signal and disagreement with more flexible models adds real information. That
matters for governance, because regulated settings often prefer simple,
interpretable models. The conditional claim was formed after the run and is
labelled as such; it needs its own preregistered test. The OOD-gate result is
the most robust finding: individual OOD flags should not consume the review
budget. See
[`reports/Confirmation_Study_Report.md`](reports/Confirmation_Study_Report.md)
and reproduce with `trustlens-confirmation-study`.

### Preregistered capacity test (v0.7.0)

The conditional claim was then tested directly. A calibrated random forest was
run at depths 1, 2, 4, 8 and unlimited on two unseen synthetic datasets and the
digits data, using new seeds. The [preregistration](docs/preregistration_capacity.md)
was committed before the run.

![Learned-router gain by forest depth](figures/capacity_gain.png)

| Hypothesis | Result |
|---|---|
| C1. Gain falls as depth rises | **Confirmed.** Negative trend in 9 of 9 groups (sign test p = 0.002) |
| C2. Gain is larger when balanced accuracy is lower | Not confirmed (ρ = −0.11, p = 0.22) |
| C3. At depth 1, the learned router beats confidence | **Confirmed.** 8 of 9 cells |
| C4. At unlimited depth, it does not | **Confirmed.** 0 of 8 cells, and clearly worse in 2 |

Raw accuracy is not the right measure of fit. On digits, logistic regression is
accurate but still gains the most from extra signals. Structural capacity
relative to the task appears to be what matters. The resulting policy
proposal is to rank by calibrated confidence for flexible models and add a
learned combination of reliability signals for constrained or interpretable
ones. See
[`reports/Capacity_Study_Report.md`](reports/Capacity_Study_Report.md) and
reproduce with `trustlens-capacity-study`.

### Preregistered generalisation and adaptive policy (v0.8.0)

A [third preregistration](docs/preregistration_generalisation.md) asked whether
the capacity effect holds for a second model family, whether a better measure
of fit exists, and whether a policy can use the effect safely.

| Hypothesis | Result |
|---|---|
| G1. Gain falls as gradient-boosting capacity rises | **Confirmed.** 7 of 8 groups (sign test p = 0.035) |
| G2. A misfit gap computed from calibration data predicts gain | **Confirmed.** ρ = +0.62, p = 0.0001; positive in all 3 datasets |
| G3. An adaptive router is never clearly worse than confidence | **Confirmed.** 0 of 59 cells |
| G4. It is clearly better in at least 25% of cells | Not confirmed. 12 of 59 (20%) |
| G5. The pattern holds on real FICO HELOC credit data | Runs in CI; reported from the first run |

The **adaptive router** chooses, from calibration data alone, between
confidence ranking and the learned combination of signals. It kept 12 of the
learned router's 13 clear wins and none of its 7 clear losses, so its mean gain
was higher. G4 missed because most cells use flexible models, where no gain is
available. See
[`reports/Generalisation_Study_Report.md`](reports/Generalisation_Study_Report.md)
and reproduce with `trustlens-generalisation-study`.

The locked governance rules are unchanged until new development evidence
supports a change. The findings are implemented as an explicit **candidate
policy** in `trustlens.governance_candidate`, which is not locked and not used by
the API. Drift still pauses everything. OOD records go to a separate audit queue
with its own capacity. The review budget is filled by the adaptive router, and
every allocation records its reason and router. Each limitation of the original experiment and how it was
handled is listed in
[`reports/Routing_Experiment_Report.md`](reports/Routing_Experiment_Report.md).

## Research contribution

TrustLens is positioned as more than a prediction benchmark. Its central
research contribution is an **evidence contract**: every material model output
should be accompanied by its provenance, uncertainty, limitation, permitted
interpretation and required human action. The proposed research tests whether
this structure helps people recognise when a prediction may be used, deferred
or rejected more reliably than a score or explanation alone.

The next study phase focuses on contemporary external validation, robustness
under population shift and a controlled comparison of three interfaces: score
only, score plus explanation, and the complete evidence contract. See the
[`research agenda`](docs/research_agenda.md) for the questions, hypotheses,
evaluation plan and publication boundaries.

The controlled human-factors study is now specified through 15 fully synthetic
vignettes covering reliable lower risk, reliable higher risk, borderline
uncertainty, drift/OOD and fairness/data limitations. The study materials are
prepared for a small independent usability pilot; no participants have yet been
recruited and no effectiveness claim is made. See the
[`pilot-study specification`](docs/pilot_study.md).

The 15 vignettes are versioned as a machine-readable instrument with a locked
scoring key and reproducible score-only, explanation and evidence-contract
rendering rules:

```bash
trustlens-pilot-materials
```

The validator prevents the materials from being labelled as a completed study.
No participant responses or effectiveness results exist yet.

## Current status

The governed tabular research engine is covered by an automated test suite.
Its locked model was evaluated once on a 200-record holdout. It achieved 0.833
higher-risk recall and reduced the predefined weighted error cost from the
majority baseline's 300 to 123, while also producing 73 false positives. See
[`docs/results.md`](docs/results.md) for the complete, limitation-aware report
and [`MODEL_CARD.md`](MODEL_CARD.md) for intended use, governance and risks.
The results report also includes confidence intervals so the small held-out
sample is not presented with false precision.
Post-hoc error-slice diagnostics also show where the locked model failed on its
historical holdout, without using those findings to retune the model.

## Architecture

The project separates model development, locked final evaluation and runtime
governance. See the rendered pipeline and full methodology in
[`docs/architecture.md`](docs/architecture.md).

## Reproducible development benchmark

TrustLens publishes a versioned, machine-readable comparison of declared model
candidates. The benchmark uses only the development partition; it never opens
or reevaluates the locked final holdout.

```bash
trustlens-benchmark --output results/development_benchmark.json
```

The artifact records the dataset checksum, split seed, error-cost definition,
ranking rule, dependency versions, fold count, metric means and standard
deviations. Candidates are ranked by lowest mean weighted error cost, then
highest mean balanced accuracy, with model name as a deterministic tie-breaker.

The controlled robustness suite adds two deterministic synthetic datasets,
paired model-cost comparisons, 95% bootstrap intervals and a documented
covariate-shift stress test:

```bash
trustlens-benchmark-suite
```

Its results are explicitly not external domain validation. They test the
benchmark machinery under controlled linear, nonlinear, balanced, imbalanced
and shifted conditions without making claims about real people or decisions.
The complete predeclared methodology and interpretation boundary are documented
in [`docs/benchmark_protocol.md`](docs/benchmark_protocol.md).

## Public reference benchmark

Version 0.3.0 tests the evaluation machinery on two real, packaged public
datasets and four deterministic model families: logistic regression, calibrated
logistic regression, random forest and histogram gradient boosting. It reports
balanced accuracy, ROC AUC, Brier score, controlled-noise degradation and a
proxy-slice recall gap.

```bash
trustlens-reference-benchmark
```

See [`reports/Reference_Benchmark_Report.md`](reports/Reference_Benchmark_Report.md)
and [`results/reference_benchmark.json`](results/reference_benchmark.json).
These cross-domain datasets check reproducibility and generality of the
benchmark code. They are **not** external credit validation, a clinical study,
or evidence that any model is safe for real decisions.

## Independent credit-domain validation

Version 0.4.0 adds a deterministic five-fold validation on the independent,
CC0-licensed FICO HELOC cleaned dataset (OpenML data ID 45554): 9,871 records
and 23 credit-domain features. Logistic regression and random forest both
achieve approximately 0.73 balanced accuracy and 0.80 ROC AUC. Reproduce it
with `trustlens-external-validation`; see
[`reports/External_Credit_Validation.md`](reports/External_Credit_Validation.md).
The source metadata does not document a collection period, so this is not
claimed as contemporary or temporal validation and does not justify lending use.

## Authenticated governance API and monitoring

The FastAPI service exposes `/health` publicly and protects the governance,
monitoring and model-registry routes with a constant-time `X-API-Key` check.
It fails closed when `TRUSTLENS_API_KEY` is unset. The bounded monitor stores
only aggregate counts and raises drift/OOD-rate alerts; it is an operational
foundation, not evidence from live traffic. The file-backed registry records
artifact checksums, metadata and append-only experiment events.

```bash
set TRUSTLENS_API_KEY=replace-with-a-secret
uvicorn trustlens.api:app --host 0.0.0.0 --port 8501
```

## Run locally or in a container

```bash
python -m pip install -e ".[dev]"
pytest
streamlit run app.py
```

```bash
set TRUSTLENS_API_KEY=replace-with-a-secret
docker compose up --build
```

## Governance audit records

The `trustlens.audit` module creates privacy-aware JSON Lines records that store
a salted input digest rather than raw feature values. Each event commits to the
previous event hash, allowing later verification that the chain was not edited
or reordered. This demonstrates audit mechanics; it is not a production logging
or privacy compliance system.

## Development and citation

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for research-integrity and development
requirements, [`SECURITY.md`](SECURITY.md) for private vulnerability reporting,
and [`CITATION.cff`](CITATION.cff) for citation metadata. Release changes are
recorded in [`CHANGELOG.md`](CHANGELOG.md). TrustLens AI is available under the
[`Apache License 2.0`](LICENSE).

## Known limitations

| Limitation | Status |
|---|---|
| Routing evidence on real credit data | Runs in CI on South German Credit and FICO HELOC, including the preregistered G5 test; uploaded as a build artifact |
| Exploratory findings unconfirmed | Tested in two preregistered studies. The OOD-gate finding replicated, and the capacity dependence was confirmed |
| One primary model | Logistic regression plus forest and boosting capacity ladders |
| No measure of fit | Misfit gap confirmed as a predictor of when extra signals help |
| Proposed policy untested | Adaptive router tested: never worse than confidence in 59 cells |
| Human factors untested | Answer leak fixed before data collection. Survey, analysis, recruitment message, information sheet and ethics checklist are ready in [`docs/pilot/`](docs/pilot/README.md); participants still needed |
| Reviewer behaviour simulated | Sensitivity analysis only, until the pilot runs |
| Old, small credit dataset (1973–75, 200-record holdout) | Open. Needs contemporary data under a licence that allows research use |
| No dated (temporal) validation | Open. Same dependency |
| Protected-group fairness | Open. The source data cannot support it; subgroup checks are diagnostics only |
| Locked rules don't use the findings | Partly addressed. A tested candidate policy implements them; locking it needs development evidence on real credit data |
| Monitoring has no live traffic | Open. Infrastructure is tested but not deployed |
| No peer review | Open. Preprints on Zenodo; `.zenodo.json` and [`docs/RELEASING.md`](docs/RELEASING.md) archive each release automatically |

## Safety and scope

This project is an educational research prototype. It must not be used to make
real lending, employment, legal, medical, or security decisions.

## Capability roadmap

- Completed: tabular evaluation, calibration, uncertainty, drift/OOD screening,
  subgroup diagnostics, explainability, human review and chained audit records.
- Completed: synthetic controlled benchmarks, cross-domain public references,
  and independent credit-domain reference validation.
- Completed: authenticated governance API, checksum-backed model registry,
  append-only experiment ledger, aggregate monitoring and alert evaluation.
- Completed: a direct test of the headline research question (governance
  routing vs confidence-only review), with a negative result, learned-router
  and OOD-gate follow-ups, imperfect-reviewer sensitivity and
  regenerated-population checks.
- In CI: the routing experiment on South German Credit (uploaded as a build
  artifact).
- Completed: preregistered confirmation on unseen data and three model
  families; pilot answer-leak fix, offline survey and aggregate-only analysis.
- Completed: preregistered capacity test (3 of 4 hypotheses confirmed), and an
  updated research report and supervisor summary.
- Completed: preregistered generalisation study (boosting ladder, misfit gap,
  adaptive router), a credit-domain G5 test in CI, and Zenodo release metadata.
- Next: run the usability pilot, report G5 from CI, a separate review capacity for OOD flags in the
  next locked release, prospective contemporary credit validation, external telemetry/alert
  delivery, managed identity/secrets, an independently reviewed human-factors
  pilot and computer-vision anomaly detection.

## Dataset

The first case study uses the UCI South German Credit dataset:
https://doi.org/10.24432/C5QG88

The dataset contains 1,000 historical records from 1973--1975. Its age,
sampling design, and limited demographic encoding are material limitations and
will be treated as audit findings rather than hidden.

The loader verifies the downloaded archive against its locked SHA-256 digest
before parsing it. This prevents an upstream change or corrupted cache from
silently altering the published experiment.

