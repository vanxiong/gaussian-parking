# 02 camera rgb views

Compare all, front-three and rear-three RGB inputs by masking the other normalized RGB views. Six slots, projection matrices, depth guidance and LiDAR points remain intact. This is RGB information masking, not physical camera removal or reduced compute.

## Select conditions

Edit `configs/student_ablation.json`: `camera_rgb_views` accepts all, front-three, rear-three.
The shipped condition is `front-three`; the baseline is `all`.
Restart the process between conditions. Do not change configuration during a run.
The effective condition is recorded in prediction/timing stats or driving evidence metrics.

## Setup and run

Follow `docs/INSTALLATION.md` in your clone first. These are source-only handoffs:
environments, external runtime, restored upstream sources, weights and results are omitted.
Run from the clone root after copying the files into your own branch:

```powershell
.\evaluation\evaluate_stationary.bat --repeats 20 --anchor-assignment deterministic
```

Compare occupied IoU, precision, recall and median inference latency. Capture once, then replay the same run for each condition using .\evaluation\evaluate_gaussianformer3d.bat --run <Windows-run-directory> --frames 1 --repeats 20 --anchor-assignment deterministic. Use several matched viewpoints. Each replay creates a separate report. Repeated timing forwards are not independent accuracy samples.

## Review and commit

Create a branch in your actual clone, copy this folder's contents over the clone,
and inspect `git diff` and `git status` before staging. Do not delete ignored local
dependencies or copy one handoff over another. The manifest lists the exact changed
and added files. Commit only the selected ablation and its documentation/tests.
The implementation was prepared with Codex; describe your own review, testing and
further changes accurately in the commit/PR. No experiments have been run by this handoff.
Baseline source commit: `819752b08f2677bd8862f5cf084a115657b8337f`.
