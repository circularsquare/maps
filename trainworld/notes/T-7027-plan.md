# T-7027 plan: tapered segments are exact at their own ends (with T-7028 in the same tree)

**Call made mid-build, 12-18 19:05 (orchestrator, to tdraw):** Thanks, T-7027 and T-7028 are in. Next in this same tree: T-7029. Your brief is C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\tdraw-brief-2.md; read it and its plan (trainworld/notes/T-7029-plan.md with the check fixes at its top), build it, and report at Code written.

**Call made mid-build, 12-18 19:29 (orchestrator, to tdraw):** Thanks, T-7029 is in (0 drawn gap breaks on her North America save). Last run in this tree: T-7025 landing 2. Your brief is C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\tdraw-brief-3.md; read it and notes/T-7025-plan.md (calls at its top: its pull goes through your lineShiftPx), build it, and report at Code written.

**Call made mid-build, 12-18 20:30 (orchestrator, to tdraw):** Review findings: artifacts/trainworld/claude-reviews/tdraw-code-written.md (VERDICT FAIL). Fix findings 1 (one-way chevrons follow the pull), 2 (T-7027: ribbon colour edges step per segment) and 4 (one copy of the pull formula); take the nits in 5 where they are cheap. Finding 3 is settled as a mid-build call at the top of notes/T-7025-plan.md: off only on 2-track pieces plus end ramps from lead-moved ends. t7005 has landed or is landing, so docs/track-rules.md is free: add R38's Code and Check entries as your report said. Then run agent_cargo.py test --full, npm run check, the TS tests you ran before, and the zoom sweep (every 0.2 zoom from 14 to 18 on her Leeds save, the crossings you shot before, one sheet), and report. A failing test: fix your own code; ask before changing a test's expected result or loosening a check.

This task is landing 1 of notes/T-7025-plan.md, and T-7028 is its landing 3. Read those two sections there, and the calls at
that plan's top (her 12-18 "keep this drawing code simpel and reuse things where possible"). This file only gives the
launch its file list and the order of work in the shared tree.

## Order in tree tdraw (her 12-18 18:40: "implementing all the visual changes at once and then visual checking all of them")
One tree holds four tasks, built by Neon runs back to back, each to Code written with its own tests and a few crops. There is
no review or landing between runs; then one Opus code review, one z14-18 sweep, one visual review and one landing round.
1. T-7027 (L1 of notes/T-7025-plan.md): one function of the end for the width chain, both ends from it.
2. T-7028 (L3 of notes/T-7025-plan.md): high speed's middle keeps one width; extra room white far out, pale only close in.
3. T-7029 (notes/T-7029-plan.md): the drawn join check places ends through `lineShiftPx`, shared with STROKE_VS.
4. T-7025 (L2 of notes/T-7025-plan.md): a line on one track of a double stays inside it; its pull goes through `lineShiftPx`.

## Production files
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS#STROKE_FS
- trainworld/app/src/map/strokeWidth.ts#HSR_WHITE_SHARE
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/ui-map.md ("High-speed track")

## Check
L1 and L3 passed the T-7025 plan check clean (notes/T-7025-check.md as committed in 626b70e34: "L1 and L3 are clean"); see
notes/T-7027-check.md.

VERDICT: simplest
