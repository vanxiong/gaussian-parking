# CMPE 249 final report (draft)

IEEE conference format, pdfLaTeX. Due Dec 2, 2026, 11:59 pm. Limit: 8 pages.

## Build

**Overleaf:** zip this `report/` folder, then New Project > Upload Project. The IEEEtran class is built in, so it compiles as is.

**Local:** `pdflatex main && bibtex main && pdflatex main && pdflatex main`

**Checked Nov 20:** compiles with no errors and no overfull lines (Tectonic 0.17, XeTeX engine), producing **7 pages including references**. The text ends at the bottom of page 6, and the references fill about half of page 7. That leaves about one page for the qualitative figure, the Team Contributions section and other TODO text. Overleaf's pdfLaTeX may break lines slightly differently.

Red `[TODO ...]` notes show in the PDF. Change `\showtodostrue` to `\showtodosfalse` in `main.tex` to hide them for submission.

## Files

| File | What it is |
|---|---|
| `main.tex` | the paper |
| `references.bib` | 16 references, written from memory; check each one before submitting |
| `figures/make_figures.py` | regenerates every plot and diagram as a vector PDF (`python make_figures.py`) |
| `figures/fig_*.pdf` | vector figures used by the paper (the `.png` copies are previews only) |

**Full checklist of what's left: [`REMAINING_TASKS.md`](REMAINING_TASKS.md).**

## Open items for Van

1. **Headline IoU.** Slides say 19.28 / 30.96 / 33.82 %, with accuracy 82.75 vs 87.82. The paper uses the 4-pose study reference (mean 15.47 %, range 13.63–18.37 %). Which run produced the slide number?
2. **Qualitative figure.** Fig. 3 needs `occupancy-comparison.png` or a driving overlay screenshot.
3. **Anchor-assignment results.** Random vs deterministic numbers from `reports/anchor_assignment_fix/RESULTS.md` (F5 in Section V).
4. **Setup details.** CPU, RAM, driver, CUDA and PyTorch versions; model config values (N = 25,600 Gaussians? backbone depth, number of refinement blocks).
5. **Mismatches with the slides.** Startup time (26 s on the slides vs 21.01 s in the docs) and speed (up to 5 m/s on the slides vs a 1 m/s default cap in the code).
6. **Optional but high value.** Run the nuScenes validation (`evaluate_surroundocc.bat`) and a LiDAR-only planning ablation.

## Open items for everyone

- The video link goes in the author block (names and GitHub link are done).
- Team Contributions section: one sentence each, matching the Git history.
- Recompile after filling the TODOs and check the PDF is still 8 pages or fewer.
