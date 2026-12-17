# T-6783 plan: landing 4 of the T-6766 page redo

The plan is `notes/T-6766-plan.md`, section "L4: no backstop timers; one list". Read that section whole, and the plan's top
("Simplest model and invariant") and "Not asked for". It was checked with the rest of the four-landing redo in
`notes/T-6766-check.md` (VERDICT: simplest). L2 and L3 landed as T-6781 and T-6782: build on master as it is now, and where
the plan's file:line readers have moved, follow the code. For the game run use NYC (the held-state probe), as T-6781 and
T-6782 did: her NA save times out loading packs on this machine. The standing checks t4214-waiting-clicks and t4170-one-path
fail on master today (T-6787): change only t4170's `swept` read as the plan says, and don't chase their other failures.

## Production files
- trainworld/app/src/game/pending.ts#changed#pendingSent#editsOut#pendingNow#pendingTaken
- trainworld/app/src/map/toolWait.ts#startClickWait#mapBehind
- trainworld/app/src/main.ts#onState
- trainworld/checks/t4170-one-path.mjs#*
- trainworld/docs/architecture.md

VERDICT: simplest (from notes/T-6766-check.md)
