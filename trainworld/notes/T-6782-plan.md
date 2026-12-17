# T-6782 plan: landing 3 of the T-6766 page redo

The plan is `notes/T-6766-plan.md`, section "L3: the tools' world is the table over the world". Read that section whole,
and the plan's top ("Simplest model and invariant") and "Not asked for". It was checked with the rest of the
four-landing redo in `notes/T-6766-check.md` (VERDICT: simplest). L2 landed as T-6781 (bb0b77f82): build on master as it
is now (pending.ts already holds the versioned patch list), and where the plan's file:line readers have moved, follow the
code. For the game run use NYC (the held-state probe), as T-6781 did: her NA save times out loading packs on this machine.
The standing checks t4214-waiting-clicks and t4170-one-path fail on master today (T-6787): don't chase those failures.

## Production files
- trainworld/app/src/game/pending.ts#pendingTaken#pendingPatches
- trainworld/app/src/map/clickMap.ts#clickWorld#setClickWorld
- trainworld/app/src/workers/clockClient.ts#patchLog#takePatch#layPatch#applyState#checkPatched#receiveMessage
- trainworld/docs/architecture.md

VERDICT: simplest (from notes/T-6766-check.md)
