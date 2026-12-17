# T-6786 plan: landing 4 of the T-6774 plan

The plan is `notes/T-6774-plan.md`, section "Landing 4: A far pan posts the network without rebuilding anything". Read that
section whole, and the plan's "Model and invariant", "Deletes", "Edit time and derived state" and "Goals". It was checked
with the four-landing split in `notes/T-6774-check.md` (round 2, VERDICT: simplest). Landings 1-3 landed as T-6774
(f29eb14eb), T-6784 and T-6785: build on master as it is now, and where the plan's file:line readers have moved, follow the
code. Budget: App logic (typecheck and one NYC game run: a far pan, then an edit; stations, marks, buildings and facilities
drawn in place at the new anchor, no false I5 banner). Ask in the report for one perf_bench NYC run for memory; don't run it
in the tree.

## Production files
- trainworld/app/src/map/networkStations.ts#buildStations#stationBoxes
- trainworld/app/src/map/networkMarks.ts#buildMarks#buildOneWayTrack
- trainworld/app/src/map/buildingNet.ts#*
- trainworld/app/src/map/facilityPlace.ts#*
- trainworld/app/src/map/network.ts#NetCache#networkStepsFrom
- trainworld/app/src/workers/clock.worker.ts#MESSAGE_HANDLERS
- trainworld/app/src/workers/clockPost.ts#netForPost
- trainworld/docs/world.md

VERDICT: simplest (from notes/T-6774-check.md)
