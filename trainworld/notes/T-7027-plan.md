# T-7027 plan: tapered segments are exact at their own ends (with T-7028 in the same tree)

**Call made mid-build, 12-18 19:05 (orchestrator, to tdraw):** Thanks, T-7027 and T-7028 are in. Next in this same tree: T-7029. Your brief is C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\tdraw-brief-2.md; read it and its plan (trainworld/notes/T-7029-plan.md with the check fixes at its top), build it, and report at Code written.

**Call made mid-build, 12-18 19:29 (orchestrator, to tdraw):** Thanks, T-7029 is in (0 drawn gap breaks on her North America save). Last run in this tree: T-7025 landing 2. Your brief is C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\tdraw-brief-3.md; read it and notes/T-7025-plan.md (calls at its top: its pull goes through your lineShiftPx), build it, and report at Code written.

**Call made mid-build, 12-18 20:30 (orchestrator, to tdraw):** Review findings: artifacts/trainworld/claude-reviews/tdraw-code-written.md (VERDICT FAIL). Fix findings 1 (one-way chevrons follow the pull), 2 (T-7027: ribbon colour edges step per segment) and 4 (one copy of the pull formula); take the nits in 5 where they are cheap. Finding 3 is settled as a mid-build call at the top of notes/T-7025-plan.md: off only on 2-track pieces plus end ramps from lead-moved ends. t7005 has landed or is landing, so docs/track-rules.md is free: add R38's Code and Check entries as your report said. Then run agent_cargo.py test --full, npm run check, the TS tests you ran before, and the zoom sweep (every 0.2 zoom from 14 to 18 on her Leeds save, the crossings you shot before, one sheet), and report. A failing test: fix your own code; ask before changing a test's expected result or loosening a check.

**Call made mid-build, 12-18 20:49 (orchestrator, answering tdraw's question 1):** Option A. The rule behind the call: a single track is never pulled for where it sits (its own offset, a station push), but every end ramp follows, whichever store holds it (Lead's end_ramp_at or TrackEase's laid_at - own). Put that in one function both paths call, not two expressions. Add the edge 38 to 39 join on Leeds to your sweep check. Question: "On Leeds save after Finding 3 (1 => end_ramp_at), edge 38 (2-track, off +-2) -> edge 39 (1-track crossover, offsets [0, -2, 2]) broke I5 drawn gap by 2.00 px because crossover singles and split legs store their end ramps in TrackEase (laid_at - own), not Lead (end_ramp_at). Option A: on 1-track pieces send (laid_at(s) - self.own) + end_ramp_at(s), which keeps Finding 3 (0 for off-centre own and station push_at) while including TrackEase end ramps so edge 38->39 joins at 0 px. Option B: revert to off_at on 1-2 track pieces. I would pick Option A because it satisfies both Finding 3 and Leeds I5."

**Call made mid-build, 12-18 21:16 (orchestrator, to tdraw):** The landing's close check (Opus) refused T-7025: artifacts/trainworld/review/close-check-T-7025-2026-12-18.md. Goal L3 got further away: a lone line on an off-centre single track with a stored ease is pulled up to half a line width off its track with nothing overlapping it (drawn.rs:175 sends TrackEase on 1-track pieces). The rule to hold: on any 1-track piece the line is drawn exactly on its track's drawn centreline. A crossover single or split leg is drawn where its track is drawn too, which is already inside the pair; the only pull is the one that keeps a one-track line inside a 2-track pair's outline. So check from the code whether TrackEase is already part of the track's drawn position (then sending it again double-counts it) and fix the one helper so a lone single gets offset 0 relative to its own drawn track, while the edge 38 to 39 join on Leeds still meets at 0 px. Add a test for a lone eased single (line on its track). Then agent_cargo.py test --full, the TS tests, npm run check, the Leeds sweep tiles for the 38 to 39 join and one lone eased single, and report. Ask before changing any other test's expected result.

**Call made mid-build, 12-18 22:06 (orchestrator, to tdraw):** The landing's close check for T-7029 needs one more piece of evidence on the final code: her North America save (C:\Users\anita\Downloads\trainsworld-north-america-day-856.save) loaded on your own Vite with this tree's current WASM and app, window.tw.invariants() showing 0 drawn gap (I5) breaks, and the same on master's build for the count it shows (38 before). Write both counts and one screenshot to artifacts/trainworld/scratch/tdraw/, add the result to notes/T-7029.md, and report Fate: done. No code changes unless the count is not 0; then stop and report the breaks.

**Call made mid-build, 12-18 22:19 (orchestrator, to tdraw):** T-7025's close check refused again (artifacts/trainworld/review/close-check-T-7025-2026-12-18.md: goal L2, where a single drawn from one track of a double joins it, the double's one-track line is pulled toward the middle and the single's isn't, opening a gap at mid zoom). Four rounds on the pull is enough: T-7025 goes to a design round. In this tree, switch T-7025's pull OFF so T-7027, T-7028 and T-7029 can land: the pull helper returns 0 for every line (one switch in the one helper, CPU and GLSL alike, with a one-line comment naming T-7025), so one-track lines draw where master draws them; keep the stride and band plumbing and end_meets_double only if the switched-off helper still needs them, else delete them. Keep T-7027, T-7028, T-7029 as they are. Then agent_cargo.py test --full, the TS tests, npm run check, her North America save's window.tw.invariants() (0 I5 breaks expected), and three Leeds sweep tiles at z15, z16, z17 at the NY Road crossover and a single-off-a-double join. Report Fate: left with T-7025's title, context and goal as what is left (the pull, re-planned).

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
