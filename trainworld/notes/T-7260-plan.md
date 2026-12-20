# T-7260 plan: deleting track beside a platform keeps what the platform needs

**Call made mid-build, 12-20 11:19 (orchestrator, answering t7260's question 1):** Orchestrator 10: the I5 parted rails banner on her day-926 Sao Paulo save is there since opening, from early-beta track she decided 12-20 is not worth fixing; no task holds it. Rerun with --banner-task T-7260 and say in your report that the banner is pre-existing on that save. Your result (0.15 km gone, 7 m stub, station kept, hover matching) is what the plan wants: finish the tests, typecheck, gates, report. Question: "T-7260 day 926 actual hover and delete succeeded, 0.15 km preview and confirmation, 6.99973 m built stub remains and station stays, but play.mjs returned red I5 parted rails, since opening. No matching parted rails task found in this TASKS.md, no task IDs to file. Is there an open P1-P3 task to name on reload for a clean rerun, or should I report left for the preexisting banner? I prefer rerunning with the matching task if available."

**Call made mid-build, 12-20 11:36 (orchestrator, to t7260):** Orchestrator 10: Neon review FIX 1 (trainworld/notes/T-7260-review.md): (1) fix: a shifted start cut in removal_bounds can land inside no_cut; advance it past any no_cut span containing it before the len - CUT_MARGIN_M check, and add the end-then-close-start cross-slot test with a no_cut. (2) make nearStation agree with platforms_on's reach (a platform overhanging two joints), so hover and delete never differ; if that needs more than the anchored-ends cache extended by the same walk, say so in the report. (3) fix the stale comment at addtrack.rs:17; the ramp trade-off stays (the keep never shrinks), name it in the report. Then full suite, typecheck, gates, report. Ask before changing an expected result.

From the diagnosis in notes/T-7260.md (p7260, Opus, confirmed on her Sao Paulo save with a WASM probe).

## Calls before building (orch 10, from the Neon plan check notes/T-7260-check.md)
- The widening goes inside `normalize_intervals` (before its end-snaps and merge), not a second pass: a keep edge `b < CUT_MARGIN_M` widens to `CUT_MARGIN_M.min(len)`, `a > len - CUT_MARGIN_M` to `(len - CUT_MARGIN_M).max(0.0)`; `normalize_against`'s loop then still expands a widened edge that lands in `no_cut`.
- Step 3's cross-slot merge must not drop a cut that bounds a slot's kept track: two slots' keep edges 4-7 m apart on one piece (staggered single-track platforms) snap outward before step 3, so no keep is lost to the midpoint check. Test it.
- The hover: `nearStation` (app/src/game/remove.ts) also counts a piece that a platform on a neighbouring piece overhangs (her case: anchor on 2305 over joint 2433 onto 2304), so toolDelete.ts asks `removalSpans` and draws the same stub the delete leaves. Typecheck (`npm run check --prefix trainworld/app`) joins the done command.
- New R88 tests go in sim/src/track/wasm/pick_removal_tests.rs. Sim plus app, so Astra.

## Cause
`TrackApi::plan_removal` (sim/src/track/wasm/links.rs) keeps each staying platform plus 4 m (step 1, `anchor_station_span`), then step 3 drops any cut within `CUT_MARGIN_M` (7 m) of a piece end or of the previous cut. With the cut dropped, the sub-piece's midpoint decides and the whole piece goes, platform stub included; the edit's validation (R42, `check_anchor` -> `room_issue`) then refuses with PlatformRoom:End ("The platform would run past the end of the track."). `removal_spans` never runs that check, so the hover promised a delete the edit refused. Reachable since T-5773 (12-08: pieces no longer join under a station, so a platform can straddle a joint); the drop came with T-5164 (12-01).

## Invariant
A removal never takes track that a staying platform keeps (its platform plus 4 m). Where a cut can't go at a keep's edge, the keep grows to the nearest place a cut can go; it never shrinks.

## Change (simplest model)
In `plan_removal`, after step 1's `normalize_against` and before step 3: a keep edge within 7 m of a piece end widens to 7 m from that end (or to the end of a shorter piece); a removed stretch under 7 m, at a piece end or between two keeps, joins the keep. Step 3's drop-and-midpoint path then can't take kept track. `removal_spans` shares the planner, so hover and edit agree. Callers (delete tool, the one-track delete, `delete_station_track`) are unchanged.

## Production files
- trainworld/sim/src/track/wasm/links.rs#plan_removal#normalize_intervals
- trainworld/app/src/game/remove.ts#nearStation

## Tests (written after the fix)
R88: a platform running 2.8 m across a joint; deleting the neighbour piece succeeds, leaves 7 m past the joint, and `removal_spans` gives the same spans. The far-end mirror. Then `agent_cargo.py test --full` and `node trainworld/checks/held-saves.mjs` (removal plans don't run on load, so none should move).

## Track rules
No rule row changes: R88 ("the delete tool stops at stations") and docs/track-and-service.md "Track removal" (platform plus a 4 m stub) already say this; the planner broke them. R88 gains the new test's name only.

## What the player will see
Deleting track just past a station's platform end works: the track goes, except a short stub of about 4-7 m past the platform end, and the hover shows the same thing the delete does. Before, a platform end lying within a few metres of a track joint made the whole delete refuse. Changelog (fix): "Deleting track just past a station no longer fails when the platform ends near a joint."

## Size
Astra (sim and app), about 60 minutes.
