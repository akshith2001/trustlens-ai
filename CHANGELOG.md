# Changelog

All notable research-software changes are documented here.

## 0.8.1 - 2026-12-14

### Added

- `trustlens.governance_candidate`: a tested, explicitly unlocked candidate
  policy implementing the routing findings. Drift pauses the system, OOD
  records use a separate audit queue and capacity, the review budget is filled
  by the adaptive router, and every allocation records its reason. The locked
  policy and the API are unchanged.
- Pilot recruitment pack: recruitment message, participant information sheet
  and an ethics and data-protection checklist in `docs/pilot/`.

## 0.8.0 - 2026-12-14

### Added

- Preregistered generalisation study (`trustlens-generalisation-study`):
  gradient-boosting capacity ladder, misfit gap (calibration Brier score minus
  the best fixed-family Brier score) and a calibration-only adaptive router;
  see `docs/preregistration_generalisation.md`.
- Credit-domain hypothesis G5 on FICO HELOC, run in CI with
  `--credit` and uploaded with the other credit evidence.
- `.zenodo.json` and `docs/RELEASING.md` so each GitHub release is archived on
  Zenodo and the preprint can be versioned.
- Research report and one-page summary updated with the generalisation study.

### Findings

- G1, G2 and G3 confirmed; G4 not confirmed (12 of 59 cells against a 25%
  bar). The adaptive router kept 12 of 13 learned-router wins and 0 of 7
  losses.

## 0.7.0 - 2026-12-14

### Added

- Preregistered capacity study (`trustlens-capacity-study`). A calibrated
  forest is run at depths 1, 2, 4, 8 and unlimited, with logistic regression
  as a reference, on unseen data and new seeds; see
  `docs/preregistration_capacity.md`.
- `forest_depth_*` primary models and recorded primary-model balanced accuracy
  per cell.
- Updated research report (v0.7.0) covering external validation and all three
  routing studies, with three figures, and an updated one-page supervisor
  summary.
- The PDF builder now embeds every figure in the document rather than a single
  hard-coded image.

### Findings

- C1, C3 and C4 confirmed: learned-router gain fell with depth in 9 of 9
  groups, beat confidence in 8 of 9 depth-1 cells and in 0 of 8
  unlimited-depth cells. C2, using balanced accuracy as the measure of fit,
  was not confirmed.

## 0.6.0 - 2026-12-14

### Added

- Preregistered confirmation study (`trustlens-confirmation-study`). The
  hypotheses, unseen datasets, three primary models, seeds, eligibility and
  decision rules were committed before the run; see
  `docs/preregistration_confirmation.md`.
- Primary-model option for the routing experiment: calibrated forest, logistic
  regression and uncalibrated gradient boosting.
- Offline pilot survey (`trustlens-pilot-survey`): one HTML file with no
  network calls and no personal data; arm assignment by link or at random.
- Aggregate-only pilot analysis (`trustlens-pilot-analysis`) with validation,
  Wilson intervals, participant-level permutation tests and a simulated mode
  that is stamped as a demonstration.
- Facilitator guide in `docs/pilot/README.md`, and `.gitignore` rules that keep
  participant responses out of the repository.
- A "Known limitations" table in the README.

### Fixed

- Protocol amendment 1: the contract arm showed `required_action`, which
  restates the scoring key. It is now withheld during the decision and shown
  as feedback afterwards. This was fixed before any data collection.

### Findings

- No preregistered hypothesis was confirmed as stated. For forest and
  boosting models, confidence remained the best router. For logistic
  regression, a learned router beat confidence in 7 of 9 eligible cells. The
  OOD-first gate was clearly worse in 23 of 25 eligible cells.

## 0.5.0 - 2026-12-14

### Added

- `trustlens-routing-experiment`: a direct test of the headline research
  question. It compares confidence-only review with margin + OOD,
  margin + disagreement and an equal-weight governance composite, against
  random and oracle references. It uses error capture at 10/20/30% review
  budgets, the area under the risk-coverage curve, ten repeated splits and
  paired bootstrap 95% intervals, across in-distribution, covariate-shift and
  measurement-noise conditions.
- Versioned evidence: `results/routing_experiment.json`,
  `reports/Routing_Experiment_Report.md` and
  `figures/routing_error_capture.png`.
- Dashboard tab presenting the routing evidence.
- CI smoke test for the routing experiment.

### Findings

- The blended governance composite captured clearly fewer errors than
  confidence-only review in 6 of 9 cells and was never clearly better. The
  hypothesis that blending reliability signals improves error routing is not
  supported.

## 0.5.1 - 2026-12-14

### Added

- Exploratory routers, labelled as added after the primary result: a
  learned router fitted on the calibration split, and an OOD-first gate that
  mirrors the governance rule order.
- Imperfect-reviewer sensitivity analysis (detection and false-overturn rates).
- Repeat-level 95% intervals for every comparison, and a regenerated-population
  check that redraws each synthetic dataset per repeat.
- CI job that runs the routing experiment on South German Credit and uploads
  the result as a build artifact; `--credit-cache` for a local archive.
- Report section listing each limitation, its status and what was done.

### Findings

- The learned router matched confidence-only review but was never clearly
  better. The OOD-first gate captured clearly fewer errors in 7 of 9 cells.
- This corrects the 0.5.0 interpretation that the results supported the gate
  structure. Individual OOD flags are not justified as an error-finding
  mechanism and need separate evidence and review capacity. The locked rules are
  unchanged pending new development evidence.

### Fixed

- The benchmark CLI test no longer downloads the dataset, so the test suite
  runs offline.
- Tests import `scripts` through pytest's configured `pythonpath` rather than
  relying on the working directory.
- The container image now includes `figures/`, which the dashboard needs to
  display its result charts.

### Limitations

- The routing experiment has not yet been run on South German Credit in this
  release, because the archive could not be fetched in the build environment.
  It is reproducible with `--include-credit`.
- Error capture assumes reviewers recognise routed errors; the human-factors
  pilot remains unrun.

## 0.4.0 - 2026-08-26

### Added

- Independent five-fold credit-domain validation on the CC0 FICO HELOC cleaned
  dataset, with reproducible JSON and Markdown evidence.
- API-key-authenticated FastAPI governance, monitoring and registry endpoints.
- Checksum-backed model registry, append-only experiment ledger and bounded
  aggregate runtime monitoring with drift/OOD alert rules.
- Hardened Docker Compose deployment and container build/run/SBOM CI workflow.

### Changed

- Raise enforced statement coverage from 75% to 90%.
- Consolidate current dependency updates, including GitHub Actions and developer
  tooling major versions.

### Limitations

- The independent dataset's collection period is undocumented, so the result is
  not presented as contemporary or prospective validation.
- Monitoring infrastructure is implemented and tested but has no live-traffic
  evidence or external alert-delivery integration.

## 0.3.1 - 2026-08-26

### Security and CI

- Require setuptools 83 or newer to resolve PYSEC-2026-3447 in CI.
- Upgrade checkout, Python setup and CodeQL actions to Node 24-compatible major
  versions.

## 0.3.0 - 2026-08-26

### Added

- Cross-domain public reference benchmark using two packaged, real datasets.
- Four-model comparison with discrimination, calibration, shift and proxy-slice
  diagnostics.
- Reproducible JSON and Markdown reference-benchmark artifacts.
- Container deployment, health check, Dependabot and contribution templates.

### Clarified

- Reference results validate benchmark mechanics across domains; they are not
  external credit-domain validation or evidence for operational use.
- Proxy feature slices are diagnostics, not protected-attribute fairness audits.

### Preserved

- Existing locked final-test metrics, uncertainty and error-analysis artifacts.

## 0.2.0 - 2026-08-26

### Added

- Versioned development benchmark with deterministic model ranking.
- Controlled synthetic robustness suite with bootstrap intervals, paired cost
  comparisons and covariate-shift stress tests.
- Machine-readable benchmark artifacts and generated Markdown report.
- Locked dataset SHA-256 verification.
- Privacy-aware, hash-chained governance audit records.
- CI benchmark smoke tests and repository contribution/security guidance.

### Changed

- Reproducibility documentation now distinguishes development, locked final and
  controlled synthetic evidence.
- Removed brittle hard-coded test counts from report generators.

### Preserved

- Existing locked final-test metrics, uncertainty and error-analysis artifacts.

## 0.1.0 - 2026-08-22

- Initial human-governed credit-risk research prototype.
