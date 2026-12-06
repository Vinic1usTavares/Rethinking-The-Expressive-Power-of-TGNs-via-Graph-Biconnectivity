# Condensation notes — Temporal Graph Biconnectivity

## Deliverable

- Source LaTeX: `paper/main_condensed.tex`
- Compiled PDF: `paper/main_condensed.pdf`
- Original (unchanged): `paper/main.tex`, `paper/main.pdf`

Compile from `paper/`:

```powershell
pdflatex main_condensed.tex
bibtex main_condensed
pdflatex main_condensed.tex
pdflatex main_condensed.tex
```

## Page budget

| Part | Pages |
|---|---|
| Title + abstract | 1 |
| Introduction (Section 1) | 1–3 |
| Main body through Conclusion (Sections 1–7) | 1–30 |
| References | 31–32 |
| Appendices A–E | 33–35 |
| **Main text strictly before References** | **30** (29 from the Introduction onward) |

The original `main.pdf` had 44 pages of main text before References (References began on
p. 45). The condensed version meets the 30-page limit with all appendices retained after the
References.

## What was compacted

1. **Layout only, no content removed.**
   - `11pt` → `10pt`; margins `1in` → `0.78in`.
   - Paragraph skip `1.5pt`, display skips `4pt` / `2pt`, compact list spacing.
   - Section/subsection/paragraph spacing reduced; captions set in `small`.
   - Two E1 figures reduced from `\linewidth`/`0.92\linewidth` to
     `0.86\linewidth`/`0.80\linewidth`; all labels and values remain legible.
   - Long `\texttt` paths received `\allowbreak` to remove overfull boxes.

2. **Verbal redundancy only (≈6% of words).**
   - Introduction: repeated status warnings consolidated; C1–C5 and
     “What this paper is not” retained.
   - Section 2: repeated motivation around removals, T1, global quantifiers, and
     block-cut structures tightened; definitions/proofs unchanged.
   - Section 3: the S9 proof keeps the type-matching induction; the MLP proof keeps the
     row-equality and event-head arguments, including the directed-reading caveat.
   - Section 4: algorithm and completeness proofs keep every step; the hierarchy discussion
     keeps the partial-order and information-content qualifications.
   - Section 5: architecture equations, neural-equivalence proof, implementation status, and
     the trained-vs-proposed ledger retained verbatim in substance.
   - Section 6, Section 7, and Appendices A–E are unchanged except for figure widths and
     path formatting.

## Fidelity checks

- 148/148 `\label`s preserved; 0 undefined references or citations.
- 18 definitions, 9 theorems, 7 lemmas, 4 propositions, 5 corollaries, 10 remarks,
  1 algorithm, and 14 numbered equations (`eq:wl` … `eq:loss`) preserved.
- Tables 1–20 and Figures 1–5 preserved with all numeric values, intervals, and footnotes.
- Experimental section is byte-identical except for two figure widths: E1/E6 values,
  Table 14 baselines, S5 control, Tables 17–18, bootstrap/Wilson intervals, and the
  weighted-vs-macro distinction are untouched.
- Appendices A–E preserved after References; cross-references remain valid.

## Scope statements kept unchanged

- Theorem 4.12 is a per-source upper bound; the all-sources/multi-source case and numeric
  `κ ≥ 2` remain explicitly open.
- S9 is separated by pair profiles (reachable-pair count); S9-global is a theorem check, not
  a statistical estimate.
- The negative results cover MP-TGNs; WA-TGNs/PINT are explicitly not covered.
- `ActorEventMLP` and the structural core are the implemented/trained artifacts;
  `dl/tgn.py`, T-GD-WL, Temporal GD-Attention, real data, E2–E5/E7, and the semantic
  temporal block-cut tree remain proposed/placeholders.

## Checklist corrections applied

The collaborator's checklist was verified item by item against the code and artifacts.

**Real errors, fixed**

- **A1** — The old explanation of the E6 F1 values as false positives was wrong. Replaced
  with the `binary_f1` convention: exact accuracy is 1.000 at Δ=1,2 and F1 = 6/8 (actor) and
  4/8 (event), the fraction of test graphs with positives. At Δ=5,∞ the single error is on an
  empty graph and does not change F1.
- **A2** — Definition of trivial-by-pair-degree now uses “every witness pair”, matching
  `oracle.trivial_event_cuts`.
- **A3** — Added the automorphism caveat to the multiplicity profile and restructured
  Theorem 4.9 into (a) unconditional equivalence, (b) actor-level identification with
  injective `c^0`, (c) unconditional graph-level existence.
- **A4** — Remark 4.16 and the Theorem 5.2 proof now condition actor identification on
  `c^0` injectivity; the readout (12) is stated to receive `κ_v(s,w)` directly.
- **A5** — Completed the neural-equivalence proof with an explicit residual injection;
  “Proof sketch” → “Proof”.
- **A6** — PINT is not a WA-TGN. Corrected the characterization to injective temporal
  message passing plus relative positional walk-count features; abstract and limitations
  now say “models with walk-based positional features”.
- **B1** — “40 S9 variants” → “40 S9 graphs (20 variants × 2 sides)”.
- **B2** — Event-multiset equality is now used only in the last paragraph; log degrees fixed
  to `log 3`, `log 5`, `log 3`.
- **B3** — Introduction now says TGN has per-node memory; TGAT uses temporal attention with
  a functional time encoding and no memory.
- **B4** — §2.4 now says the minimum cut, not the flow, is a subset of `S_v`.
- **B5** — Table 14 caption states that the pair-task actor mask excludes `s` and `w`.
- **B6** — S5 paragraph renamed; Wilson intervals `[51,100]`/`[15,85]` and the structural
  baseline's 100% on S5-global added.
- **B7** — “Theorem 4.6 and Proposition 4.8”.
- **C items** — S1 wording (3 graphs × 2 folds), S9 event F1 52.5% (recall ~36%), speedups
  “grow with stream length”, Appendix B.4 incremental description, Table 8 dominator cost
  `O(Ah)` with `h` defined, “340 distinct streams/graphs/sequences” and “920 configurations”,
  cross-references to Remark 2.12 and “below”, `T-D-WL` formatting, Theorem 3.3
  `include_eid=False`, and the LayerNorm injectivity sentence.

**Verified non-errors / justified**

- **Zhang et al. attribution** — the exact wheel/double-cycle pair does not appear in
  arXiv:2301.09505, so the text now says “in the style of the SPD-WL counterexample of
  Zhang et al.” instead of attributing the pair to them.
- **Cooper–Harvey–Kennedy citation** — `TR06-33870, Rice University, 2006` is the standard
  tech-report citation and was kept.
- **Souza et al. results** — NeurIPS 2022 confirms Proposition 6 (injective MP-TGNs match
  temporal WL) and Proposition 3 (sufficiently deep MP-TGNs do not need memory); the paper's
  use of these statements is correct.

## Second checklist corrections

**Real errors, fixed**

- **Thm 5.2 (proof gap)** — statement now fixes the concrete initial color `c^0(v) = hash(x_v)`,
  with the hash injective on the finite set of feature vectors. Base case proves `h^(0)` and
  `c^0` determine each other; the inductive hypothesis is strengthened to mutual determination
  (`h^l <-> c^l`), and the step adds the explicit converse: equal `h^(l+1)` gives equal
  `(h^l, m)` by injectivity of `g`, hence equal `c^l` and equal multiset, hence equal `c^(l+1)`.
  The reverse direction is now explicit too: equal `c^(l+1)` gives equal `c^l` and equal
  multisets; the attention average is a symmetric function of `h_v^l` and
  `{{(phi(v,u), h_u^l)}}`, hence determined by `c^(l+1)`; therefore `m_v = m_v'` and
  `h^(l+1)` agrees. The theorem also states that the hash is injective on the finite set of
  update inputs at each round, which the reverse direction uses.
  Item (ii) follows from the same argument.
- **Remark 4.16** — now reads "including, tagged by `c^0(v)`, every `kappa_v(s,w)`", so the
  statement is condition-free before the qualification about isolating `v`.
- **S5 (non sequitur)** — now: baseline scores 100% while the control reaches only 50%
  (2 of 4 graphs), so the control does not show the MLP learns the global task.
- **Intro citations** — `[12,13]` (Holme–Saramäki; Kazemi survey) moved from "no memory" to
  after "timestamped interactions"; TGN/TGAT keep their own citations.
- **§6.3 clarity** — "At Δ=1 and Δ=2, the exact accuracy is 1.000 …"; "fraction of the eight
  test graphs".

**Verified non-error**

- **E6 event `4/8`** — reproduced the E6 split (`scripts/17_e6_robustness.py`,
  `split_graphs(seed=42)`): Δ=1,2 gives actor 6/8 and event 4/8 non-empty test graphs;
  Δ=5,∞ gives 5/8 and 3/8. Table 17 counts the 40 generated graphs, not the 8 test graphs,
  so the test-set `4/8` is correct but not derivable from that table.

**Layout after fixes**

- 35 pages total; body (Introduction-Conclusion) ends on p. 31 with four lines, References
  start on p. 31, appendices p. 32-35. This is within the authorized ~5-7 extra lines.
- 148 labels; Tables 1–20 plus Table 21 (appendix); Figures 1–5; no undefined references or
  citations; only overfull box is 0.69 pt in Table 2 (R8b).
