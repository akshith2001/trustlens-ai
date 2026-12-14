# Workshop paper: When Is Confidence Enough?

`trustlens_routing.tex` reports the four routing studies in about four pages
plus references. Every number in it comes from the committed files in
`../results/`.

## Build

```bash
cd paper
latexmk -pdf trustlens_routing.tex
```

## Before submitting

1. Choose a venue: a workshop on trustworthy ML, human–AI collaboration or
   uncertainty at a major ML or HCI conference. Check its deadline, page limit
   and whether review is double-blind.
2. Move the body into the venue's official LaTeX template.
3. For double-blind review, set `\anonymoustrue` near the top. This hides your
   name and the repository link. Also avoid linking the GitHub repository in
   the submission system.
4. If the FICO HELOC result (G5) has come back from CI, add one sentence to the
   Limitations paragraph reporting it, whatever it shows.
5. Ask a referee or a colleague to read it before you submit.

Preprints: workshop papers can usually also be posted to Zenodo or arXiv.
Check the venue's policy first.
