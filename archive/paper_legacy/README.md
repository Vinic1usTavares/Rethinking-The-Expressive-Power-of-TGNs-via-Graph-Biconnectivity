# Legacy paper files

These files are preserved for provenance only. The primary manuscript is now
`paper/main.tex` (compiled to `paper/main.pdf`).

- `main.tex`, `main.pdf` — pre-condensation manuscript, with uncommitted text
  improvements that were carried into the condensed `paper/main.tex`.
- `projeto_final.tex` — course template for the earlier project stage.
- `CONDENSATION_NOTES.md` — record of the condensation, layout, fidelity, and
  checklist corrections.

Compile the primary manuscript from `paper/` with:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
