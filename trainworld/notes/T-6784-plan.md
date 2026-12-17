# T-6784 plan: landing 2 of the T-6774 plan

The plan is `notes/T-6774-plan.md`, section "Landing 2: Track drawing stays in world units until it is posted". Read that
section whole, and the plan's "Model and invariant", "Deletes", "Edit time and derived state" and "Goals". It was checked
with the four-landing split in `notes/T-6774-check.md` (round 2, VERDICT: simplest). Landing 1 landed as T-6774
(f29eb14eb): build on master as it is now, and where the plan's file:line readers have moved, follow the code. This landing
measures the worker's memory once: ask for one `perf_bench` NYC run in your report (the orchestrator starts it); don't run it
in the tree.

## Production files
- trainworld/app/src/map/trackStrokes.ts#StrokeBuilder#strokesOfPieces
- trainworld/app/src/map/networkEdges.ts#buildEdges#EdgeEntry
- trainworld/app/src/map/network.ts#networkStepsFrom
- trainworld/app/src/workers/clockPost.ts#netForPost#StrokeSender
- trainworld/app/src/workers/clockMain.ts#edgeDrawn#drawnLists#railLists#postTrackAhead

VERDICT: simplest (from notes/T-6774-check.md)
