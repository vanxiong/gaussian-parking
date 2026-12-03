# CMPE 249 final report: what still needs doing

Due **Dec 2, 2026, 11:59 pm** (hard cutoff Dec 3, 5 pm).
Deliverables: 8-page LaTeX PDF report (50 pts), public GitHub repo with each member's commits (30 pts), 2-minute video (20 pts).

The draft (`main.pdf`) compiles to 7 pages. Every item below shows as a red `[TODO ...]` note in the PDF, except the ones under "Before submitting".

Tick items off as they're done: change `[ ]` to `[x]`.

---

## Anyone can do now

- [x] **1. GitHub link** (author block): added as `github.com/vanxiong/gaussian-parking`. The repo must still be public, or the professor must be added as a collaborator.
- [ ] **2. Video link** (author block). Replace `https://youtu.be/TODO` once the 2-minute video is uploaded.
- [ ] **3. Team Contributions** (last section). Write one sentence per person. Make it match the Git commit history, because individual contribution is graded from that.

## Van needs to answer (needs the machine, configs or runs)

- [ ] **4. Headline accuracy number** (Section IV-C). The slides say 19.28% IoU, 30.96% precision, 33.82% recall, and 82.75% vs. 87.82% accuracy. The paper uses the ablation study's reference, a mean of 15.47% IoU (13.63–18.37% across poses). Which run produced the slide numbers? Agree on one official number and make the abstract match.
- [ ] **5. Qualitative figure** (Fig. 2, currently an empty box). This needs a screenshot of predicted occupancy vs. LiDAR, for example `occupancy-comparison.png` or a driving overlay (purple = model, yellow = LiDAR). A screenshot can be a raster image; only diagrams and plots must be vector.
- [ ] **6. Hardware and software versions** (Section IV-A): CPU, RAM, GPU driver, CUDA version and PyTorch version.
- [ ] **7. Model config details** (Section III-B): confirm the number of Gaussians N (25,600?), backbone depth, number of refinement blocks and loss terms.
- [ ] **8. Anchor-assignment results** (Section V, F5). Add the random vs. deterministic numbers from `reports/anchor_assignment_fix/RESULTS.md`.

## The slides and the code disagree: pick one answer

- [ ] **9. Top speed** (Section III-F). The slides say "up to 5 m/s"; the code allows a 0.2–6 m/s cap with a 1 m/s default.
- [ ] **10. Startup time** (Section IV-F). The slides say 26 s; the docs say 21.0 s.

## Optional (makes the paper stronger)

- [ ] **11. Run the nuScenes validation** (`evaluate_surroundocc.bat`, Section V, F1). This shows whether the low IoU comes from the domain gap or from how we score. It's the single most useful number still missing.
- [ ] **12. Training input resolution** (Section V, F3). Check the config to support or reject the explanation for why higher resolution hurt.

## Before submitting

- [ ] **Check all 16 references** in `references.bib` against each paper's own page (title, authors, venue, year). They were written from memory, so check the GaussianFormer3D entry first.
- [ ] **Hide the TODO notes.** Near the top of `main.tex`, change `\showtodostrue` to `\showtodosfalse`, then recompile.
- [ ] **Check the page count** after recompiling: 8 pages or fewer.
- [ ] **Confirm the repo is public** (or the professor is a collaborator) and that every member has commits.
- [ ] **Record and upload the 2-minute video.**
- [ ] **Submit the final PDF.**

---

### How to edit and recompile

Upload `overleaf-upload.zip` to Overleaf (New Project → Upload Project) and share that project with the group. Edit `main.tex` there, and Overleaf recompiles the PDF automatically. Use the Drive copy as a backup only; editing separate copies in Drive will make them drift apart.
