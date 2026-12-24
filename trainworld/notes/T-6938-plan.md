# T-6938: no new plan, code landed; only an optional timing is left

Read-only planner, 12-20, master 02184f592. Nothing run. The 12-18 plan this file held (in git at b22d6987b) was built and landed as
1181ad62a (tree t6938, 12-18, +74 -32); notes/T-6938.md is the builder's record and notes/T-6938-check.md the plan check.

**What is on master:** `keepKids` and `keepHtml` (app/src/map/screenPlace.ts) write every build tool mark into its live
DOM, keeping nodes that match. Used by labelLayout.ts `tagLines`, toolMarks.ts `showTag` and `placeMarks`, stationTool.ts
(ghost groups, `el`), stationPort.ts, busDraw.ts, ferryDraw.ts and buildingDraw.ts (grep: 25 uses in 8 files). The check's
two fixes went in: namespace compared, spinner found at top level and nested.

**The task's goal is met.** Goal: "Moving the camera with a build tool rebuilds no tag rows or ghost paths unless they
change." The builder's Berlin game run counted added DOM nodes per camera step: free station 15 jumps, snapped station 10
wheel steps (paths did redraw), track tool 15 jumps, bus 10 jumps: 0 added nodes in every case, and the tags read the
same as a fresh write.

**What is left** (the task's Context): the fps_bench timing on her Asia save, station and track tools, master against
the commit before 1181ad62a in one hold. The plan expected about 1 ms a frame, with a tie possible. It changes nothing a
player sees and decides nothing: T-6894 was closed on her 12-17 feel test on 8800 ("pan speed feels great"), and the
remaining pan cost is T-6946 (no-tool frames) and T-6939 (terrain tint).

Suggested close:
`tasks.py done T-6938 --outcome "Landed 1181ad62a (12-18): build tool marks keep their DOM nodes; camera moves with station, track and bus tools add no nodes (Berlin game run, 50 steps). fps timing not run: about 1 ms a frame expected, and her 12-17 pan feel test already passed."`

If the orchestrator still wants the figure (for a changelog line), it is a Sonnet bench builder, about 15 min:
`bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/fps_bench.mjs <dist> --save asianita-day633 --workers 0 --tool station|track --label ..."`
for a dist at 1181ad62a~1 and one at master, master's parent first, four runs; report drag_pan, street_pan, city_pan and
zoom_sweep (fps, p95, jank, overlayDrawMs). No code.

VERDICT: no plan (done on master)
