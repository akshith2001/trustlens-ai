# Running the TrustLens usability pilot

This folder holds everything needed to run the small usability pilot described
in [`../pilot_study.md`](../pilot_study.md). The pilot is for improving the
materials, not for proving that the evidence contract works.

## 1. Before you start

Ready-to-edit materials:
[`recruitment_message.md`](recruitment_message.md),
[`information_sheet.md`](information_sheet.md) and
[`ethics_checklist.md`](ethics_checklist.md). Work through the checklist
before recruiting anyone.

- Ask your university or supervisor whether this pilot needs ethics review.
  Collect no data before you have that answer.
- Recruit 6–12 consenting adults, about the same number per arm. Friends and
  colleagues are fine for a materials pilot, but note this in any write-up.

## 2. Build and share the survey

```bash
trustlens-pilot-survey   # writes docs/pilot/trustlens_pilot_survey.html
```

The page is a single offline file. It sends nothing over the network and asks
for no names, emails or financial details. Share it directly or host it on
GitHub Pages.

To balance arms, give each participant a link with a fixed arm:

- `trustlens_pilot_survey.html?arm=score`
- `trustlens_pilot_survey.html?arm=explain`
- `trustlens_pilot_survey.html?arm=contract`

Without `?arm=`, the page assigns an arm at random.

Each participant downloads a CSV at the end and sends it to you. The file holds
a random code (for example `P-3FA91C02`), the arm and their 15 answers.

## 3. Store responses safely

Put the CSVs in a `pilot_responses/` folder. That folder is in `.gitignore`;
participant-level files must never be committed or published.

## 4. Analyse

```bash
trustlens-pilot-analysis pilot_responses/*.csv --report reports/Pilot_Analysis.md
```

The report is aggregate-only: per-arm accuracy, critical errors, confidence,
time, and participant-level permutation tests for contract vs score and
contract vs explain. With 6–12 people these tests are descriptive; the pilot is
not powered to show an effect.

To check the pipeline without real people:

```bash
trustlens-pilot-analysis --simulate 4 --report /tmp/demo.md
```

Simulated participants have `SIM-` codes, and the report is stamped
**SIMULATED DEMONSTRATION**. Never present it as study data.

## 5. What to look for

Look for wording participants found confusing, cases that everyone got right
or wrong (too easy or ambiguous), fatigue across the 15 cases, and any unsafe
interpretations in the critical-error count. Record changes as numbered
protocol amendments in `../pilot_study.md` before any larger study.
