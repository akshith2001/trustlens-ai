# Ethics and data-protection checklist (complete before recruiting)

This is a planning aid, not ethics approval. Ask a supervisor, prospective
supervisor or institution whether formal review is required.

## Before recruiting

- [ ] Confirmed with a supervisor or institution whether ethics review is
      needed, and recorded the answer and date in `../pilot_study.md`
- [ ] Filled in the contact email and withdrawal date in
      `information_sheet.md` and `recruitment_message.md`
- [ ] Generated the survey (`trustlens-pilot-survey`) and opened it once in
      each arm (`?arm=score`, `?arm=explain`, `?arm=contract`)
- [ ] Ran `trustlens-pilot-analysis --simulate 3` to confirm the pipeline works
- [ ] Planned which participants get which arm, to keep arms balanced

## Participants

- [ ] Adults (18+) only; the consent screen requires confirmation
- [ ] No one who reports to you or depends on you (avoid pressure to join)
- [ ] Recruited individually, with an easy way to say no

## Data

- [ ] Response CSVs saved only in `pilot_responses/` (git-ignored) or another
      private location
- [ ] Mapping of random codes to people **not kept**, unless needed for
      withdrawal; if kept, stored separately and deleted after the withdrawal
      date
- [ ] Only aggregate results from `trustlens-pilot-analysis` shared or
      published

## After the pilot

- [ ] Recorded problems found (confusing wording, too-easy or ambiguous cases,
      fatigue) as numbered protocol amendments in `../pilot_study.md`
- [ ] Deleted raw response files once the analysis and amendments are complete,
      unless review required them to be kept
- [ ] Reported the pilot as a materials pilot, not as evidence that the
      evidence contract works
