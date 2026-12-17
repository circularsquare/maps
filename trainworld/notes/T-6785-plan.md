# T-6785 plan: landing 3 of the T-6774 plan

**Call made mid-build, 12-17 04:49 (orchestrator, to t6785):** Review findings: C:/Users/anita/projects/maps/artifacts/trainworld/gemini/t6785-review.md (Neon, VERDICT FIX, 1 finding: drawnJoins bandViews still scales by the anchor's latitude while checking every latitude, so a far north-south pan can raise a false I5 banner). Fix it at its owner (each join judged at its own latitude), then typecheck, gates and one NYC game run with a far north-south pan showing no I5 banner. A failing test: fix your own code and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule. Report with Fate: done or left.

The plan is `notes/T-6774-plan.md`, section "Landing 3: Line drawing and train samples stay in world units". Read that
section whole, and the plan's "Model and invariant", "Deletes", "Edit time and derived state" and "Goals". It was checked
with the four-landing split in `notes/T-6774-check.md` (round 2, VERDICT: simplest). Landing 1 landed as T-6774
(f29eb14eb) and landing 2 as T-6784: build on master as it is now, and where the plan's file:line readers have moved,
follow the code. T-6789 (notes/T-6789-plan.md) runs after this and changes `joinLineAxes` in networkLines.ts: leave that
function's axis rule as it is. Budget: App logic (typecheck and one NYC game run: a far pan, then an edit; lines and trains
drawn in place at the new anchor, no false I5 banner). Ask in the report for one perf_bench NYC run for memory; don't run it
in the tree.

## Production files
- trainworld/app/src/map/networkLines.ts#buildLines#rowStrokes#addAlong
- trainworld/app/src/map/network.ts#SHIFT_REACH
- trainworld/app/src/map/drawnJoins.ts#*
- trainworld/app/src/workers/clockMain.ts#lineLists#lineDrawn#tablesForRuns#layRuns#drawnLines
- trainworld/app/src/workers/clockPost.ts#netForPost

VERDICT: simplest (from notes/T-6774-check.md)
