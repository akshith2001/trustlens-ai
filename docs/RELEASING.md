# Releasing and archiving TrustLens

Each GitHub release can be archived on Zenodo with its own DOI. Updating the
preprint keeps supervisors and readers on the current results.

## One-time setup (about 5 minutes)

1. Sign in to [zenodo.org](https://zenodo.org) with GitHub.
2. Open **Account → GitHub** and switch on `akshith2001/trustlens-ai`.

From then on, Zenodo archives every published GitHub release using the
metadata in [`.zenodo.json`](../.zenodo.json), and the record links back to the
existing preprint (DOI 10.5281/zenodo.22664688).

## Each release

1. Make sure CI is green on `main`, and download the
   `routing-experiment-south-german-credit` artifact from the latest run. It
   contains the credit-domain routing results and the preregistered G5 test.
2. Add those results to the repository (see "Credit-domain evidence" below)
   and commit them.
3. Bump the version in `pyproject.toml`, `src/trustlens/__init__.py`,
   `CITATION.cff` and `tests/test_package.py`, and add a `CHANGELOG.md` entry.
4. Rebuild the documents:

   ```bash
   cd reports
   python build_research_report.py && python build_pdf_from_docx.py
   python build_one_page_summary.py
   ```

5. On GitHub, create a release tagged `vX.Y.Z` and paste the changelog entry.
   Zenodo mints a software DOI within a few minutes.

## Updating the preprint

The preprint is a separate Zenodo record. Open it, choose **New version**,
upload the rebuilt `TrustLens_AI_Research_Report.pdf`, update the description
and version, and publish. The concept DOI stays the same, so existing links and
CV entries keep working, and each version gets its own DOI.

## Credit-domain evidence

The CI artifact holds `routing-credit.*` and `generalisation-credit.*`. Copy:

- `routing-credit.json` → `results/routing_experiment_credit.json`
- `routing-credit.md` → `reports/Routing_Experiment_Credit_Report.md`
- `generalisation-credit.json` → `results/generalisation_credit.json`
- `generalisation-credit.md` → `reports/Generalisation_Credit_Report.md`

Do not rerun G5 until it gives the result you want. Its hypothesis was fixed
in `docs/preregistration_generalisation.md`; report the first CI result.
