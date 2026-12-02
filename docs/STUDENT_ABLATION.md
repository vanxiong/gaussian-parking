# 01 planner semantic cost

Compare enabled versus disabled learned semantic planning costs. Current LiDAR clearance and all inference, freshness, braking and collision checks stay active. The disabled path clears accumulated semantic costs every update. This isolates planner utility, not inference speed.

## Select conditions

Edit `configs/student_ablation.json`: `semantic_cost` accepts enabled, disabled.
The shipped condition is `disabled`; the baseline is `enabled`.
Restart the process between conditions. Do not change configuration during a run.
The effective condition is recorded in prediction/timing stats or driving evidence metrics.

## Setup and run

Follow `docs/INSTALLATION.md` in your clone first. These are source-only handoffs:
environments, external runtime, restored upstream sources, weights and results are omitted.
Run from the clone root after copying the files into your own branch:

```powershell
.\drive_gaussianformer3d.bat --headless --evaluation-snapshots
```

Use identical start/goal, speed cap, scene and timeout for each pair. Record success/failure, collisions, minimum clearance (if available in logs), completion time and final pose error. Run multiple matched scenarios; report failures too.

## Review and commit

Create a branch in your actual clone, copy this folder's contents over the clone,
and inspect `git diff` and `git status` before staging. Do not delete ignored local
dependencies or copy one handoff over another. The manifest lists the exact changed
and added files. Commit only the selected ablation and its documentation/tests.
The implementation was prepared with Codex; describe your own review, testing and
further changes accurately in the commit/PR. No experiments have been run by this handoff.
Baseline source commit: `819752b08f2677bd8862f5cf084a115657b8337f`.
