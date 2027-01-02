# T-8798: city streets landing during a click don't misplace trains

**Call made mid-build, 01-02 05:56 (orchestrator, to streetsland):** Opus passed your change. One thing is left, and it is quick: gates.mjs refuses the new track test streets_away_from_buses_leave_owed_edits_alone, since no row of docs/track-rules.md names it and the count of such tests may only go down. Move its case into the existing test in streets_rework_tests.rs it fits best (rename nothing), change no production code, then run agent_cargo.py test streets_rework_tests and last node trainworld/checks/gates.mjs. It should land within about 15 minutes, so do only this and report in three lines.

Cause, seen by T-8785's run and confirmed by reading (artifacts/trainworld/review/whysamples-T-8785-final-20270102050712035329-opus.md, part B; notes/T-8785.md): `add_pack_streets` settles owed edits (`pay_owed`) before it knows whether any bus is affected. About 28 s after a load it can land between the early state of a click and that state's run tables. The state then goes out with new timings, old line samples and old trips: trains of the clicked lines stand beside their track, up to 890 m measured on the lines listed, for about a second, up to 30 s at 1x with quick clicks. It never lasts until a refresh.

## Rule
**Only the follow-up settles what answered edits owe. Something landing from outside settles nothing unless it changes a service, and then the begun state always starts again.**

## Change
- `TrackWorld::rework_buses` splits in two: finding the bus lines whose pace the new grid moves (reads only: the box test, the paces with and without the grid, the BRT lines that come along), and timing those lines again. Other callers keep one call that does both.
- `add_pack_streets`: put the grid in, find the lines, and return 0 without touching services when there are none. Only otherwise `pay_owed`, then time them again.
- **The bus lines are found once, before `pay_owed`.** An answered edit has already changed the network when it is owed, and `pay_owed` never touches `line_bus`, `line_exists`, route points or lanes, so a second search would give the same list (notes/T-8798-check.md, 6). The count returned keeps its meaning: -1 for bad arrays, else the bus lines timed again.
- **The step that can go wrong quietly:** `pay_owed` must see the same streets as today, without the new grid. So the grid is taken out again before it and put back after, then the lines are timed.
- Finding pops the last grid and puts it back: with the first speeds (`area` none) every bus counts as moved, as today; no bus at all is 0.
- `ensureStreets` (clockGround.ts) stays as it is: above 0 it already calls `sendStateOutside(true)`.
- In `followSteps`, under `?patch=check` only: complain when `owes_trains()` is false at the end of an early state that began with trains owed. That catches any later call of this kind.
Turned down: `forget()` after the landing (mends the samples, not the old trips), looking at `owed_left()` at the run tables (hides this one case), making the streets wait for the follow-up (a bus edit waits for its streets while the follow-up waits for that edit: both would hang).

## What the player will see
Nothing but trains staying on their track in that moment. No text. Changelog (`track`): "trains no longer jump beside their track when you edit right after opening a game", if the builder's run shows it.

## Production files
- `trainworld/sim/src/track/world/load.rs#TrackWorld::rework_buses`
- `trainworld/sim/src/track/wasm/world_data.rs#TrackApi::add_pack_streets`
- `trainworld/app/src/workers/clockFollowUp.ts#followSteps`

## Tests
- `app/src/workers/groundOrder.test.ts`: a stop click on a running line, with streets landing away from every bus after each piece of the early state. Trains are still owed until the follow-up settles them, and there is no T-4149 message. Seen to fail on master.
- Beside it: streets landing under a bus line still start the state again and send its trips.
- The existing Rust tests of `rework_buses` keep their expected results.

## Done
`agent_cargo.py check`, the bus tests, `agent_cargo.py wasm` (groundOrder.test.ts loads it) and the test above, typecheck, gates. No figures change: a landing that moves no bus now settles nothing, so on a big save it also saves a whole settle in one block. About 45 minutes, Neon; an Opus review.
