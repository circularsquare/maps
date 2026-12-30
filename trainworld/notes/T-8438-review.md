I read the diff, the whole branch files where needed, the plan and its check. I ran nothing. I found no fault in areas 1 and 3 (needed, drawn or built crossovers; undo, redo and money).

**To fix**

1. **Old save, automatic crossovers off: opening it can cost a stopped line its crossovers for good.**
   - Where: `wasm/saves.rs:440`, `world/planned_xo.rs:65`.
   - Steps on master: accept a crossover offer, delete track mid-line, save before leaving Edit stops on any line. Open the save on this build.
   - The broken line has no path, so its planned crossovers count as unused. They go with no undo and no notice.
   - Redrawing the track then leaves the line stopped (the new gap case asserts this with the setting off). On master the crossovers are still there for it.
   - The plan accepts this loss for an edit, where undo exists; at load there is none.
   - Fix: skip the load pass when automatic crossovers are off. With them on, redrawing lays them again.

2. **Every edit and hover trial walks the track around planned crossovers anywhere on the map.**
   - Where: `net/planned_xo.rs:146-158`, `track_from` at `:123`.
   - `lines_on_edge` leaves out return runs, so a crossover used only on the return run is walked every time too.
   - The walk takes the newest node first and revisits a node whenever a shorter way turns up, so a dense yard repeats work. A level change over many pieces runs it once per trial.
   - The builder counted route searches, settled states and lines asked, so "none does more" doesn't cover this walk.
   - It is also bigger than the plan, which only moved `lines_near`, and it is why t6901 changed.
   - Fix: go back to master's 2 km grid box, and use the same box to test whether the edit was near. Count this work in `edit-work.mjs --saves big`.

3. **The builder's open point: the player is pointed at the wrong track.**
   - Where: `wasm/gap.rs:980-995`.
   - Steps: a planned line gets round a one-way piece on planned crossovers; delete track on a later hop. The crossovers go, and the earlier hop is named as one-way track before the gap is reached.
   - It is uncommon: it needs unbuilt crossovers, a one-way piece only they get round, and the deletion further along. But turning that piece round leaves the line stopped.
   - `gap_tests.rs:483` now builds everything first, which hides the case.
   - Fix: look for a gap on every hop before naming a one-way piece, and put the test's planned scene back.

**Changed expected results**
- t7319 (four cases) and t7736 are what the plan says.
- t6901 follows only from the new walk, so it goes back with fix 2.

**Minor, not counted:** `world/planned_xo.rs:44-46` removes all unused crossovers in one batch, so one refusal keeps them all, and Construct all would then charge for them. I found no steps that cause a refusal.

VERDICT: FIX 3
